"""Verify persisted DAVIS results; never construct a model or load a checkpoint."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.preprocessing.sam2_masks import CONFIG, SHA, WEIGHT, fingerprint

sys.path.insert(0, str(Path("models/checkpoints/davis_eval").resolve()))
from davis2017.metrics import db_eval_iou, db_eval_boundary

BASE = Path("outputs/metrics/boundary_loss/davis")
PLOTS = Path("outputs/plots/boundary_loss/davis/verification")
ROOT = Path("data/raw/DAVIS/subset")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decode(bits, count, shape):
    pixels = int(np.prod(shape))
    check(bits.dtype == np.uint8 and bits.shape == (count, (pixels+7)//8), "invalid packed dimensions")
    return np.unpackbits(bits, axis=1, count=pixels).reshape(count, *shape).astype(bool)


def overlay(image, gt, pred, obj, label):
    with Image.open(image) as im:
        rgb = np.array(im.convert("RGB"))
    target = gt == obj
    valid = gt != 255
    painted = rgb.copy()
    for mask, color in [(target & pred, (0,220,80)), (target & ~pred, (0,180,255)),
                        (~target & pred, (255,60,50))]:
        painted[mask & valid] = color
    panel = Image.blend(Image.fromarray(rgb), Image.fromarray(painted), .55)
    panel.thumbnail((480,300))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0,0,470,18),fill="black")
    draw.text((3,2),label,fill="white")
    return panel


def main():
    folder = BASE/"full/cpu"
    out = BASE/"verification"
    out.mkdir(parents=True,exist_ok=True)
    PLOTS.mkdir(parents=True,exist_ok=True)
    saved = json.loads((folder/"summary.json").read_text())
    expected = {"summary.json"}
    frames, objects, thirds = [], [], []
    errors = []
    check(fingerprint(WEIGHT)==SHA, "teacher fingerprint")
    with ZipFile(ROOT.parent/"trainval.zip") as archive:
        seqs = sorted(archive.read("DAVIS/ImageSets/2017/val.txt").decode().split())[:3]
        names = archive.namelist()
    check(seqs==[v["seq"] for v in saved["videos"]], "sequence inventory")
    for seq,video in zip(seqs,saved["videos"],strict=True):
        images = sorted((ROOT/"JPEGImages/480p"/seq).glob("*.jpg"))
        masks = [ROOT/"Annotations/480p"/seq/(p.stem+".png") for p in images]
        for paths in (images,masks):
            prefix = "DAVIS/"+paths[0].parent.relative_to(ROOT).as_posix()+"/"
            check([p.name for p in paths]==sorted(n[len(prefix):] for n in names
                  if n.startswith(prefix) and n.endswith(paths[0].suffix)), "source inventory")
        content = hashlib.sha256("".join(fingerprint(p) for p in images+masks).encode()).hexdigest()
        labels = [np.array(Image.open(p)) for p in masks]
        h,w = labels[0].shape
        ids = sorted(set(np.unique(labels[0]).tolist())-{0,255})
        check(ids==video["objects"], "object identities")
        for p,gt in zip(images,labels,strict=True):
            with Image.open(p) as im:
                check(im.size==(w,h) and gt.shape==(h,w),"source dimensions")
        for obj,means in zip(ids,video["object_JF"],strict=True):
            name = f"{seq}_{obj}"
            expected.update({name+".json",name+".npz"})
            rec = json.loads((folder/(name+".json")).read_text())
            result = rec["result"]
            check(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()==rec["digest"],"result digest")
            bundle = folder/(name+".npz")
            check(fingerprint(bundle)==result["mask_sha"],"prediction digest")
            indices = [p.stem for p in images[1:]]
            ident = dict(seq=seq,obj=obj,sha=SHA,config=CONFIG,device="cpu",content=content,
                         frames=indices,protocol="first-box-independent-object-v1")
            check(result["identity"]==ident and [r["frame"] for r in result["scores"]]==indices,"frame identity/order")
            y,x=np.where(labels[0]==obj)
            check(result["box"]==[x.min(),y.min(),x.max(),y.max()],"initial box")
            with np.load(bundle,allow_pickle=False) as z:
                check(z.files==["shape","bits"] and z["shape"].tolist()==[h,w],"native bundle schema")
                predictions=decode(z["bits"],len(indices),(h,w))
            rows=[]
            for i,(gt,m,ref) in enumerate(zip(labels[1:],predictions,result["scores"],strict=True),1):
                target,void=gt==obj,gt==255
                with np.errstate(invalid="ignore"):
                    j=float(db_eval_iou(target,m,void))
                    f=float(db_eval_boundary(target,m,void))
                check(ref["absent"]==(not target.any()),"absence mismatch")
                errors.extend([abs(j-ref["J"]),abs(f-ref["F"])])
                rows.append(dict(seq=seq,obj=obj,frame=indices[i-1],width=w,height=h,J=j,F=f,JF=(j+f)/2,
                                 absent=not target.any(),empty=not (m & ~void).any(),void=int(void.sum()),
                                 tp=int((target&m).sum()),fp=int((~void&~target&m).sum()),fn=int((target&~m).sum())))
            table=pd.DataFrame(rows)
            frames.extend(rows)
            scores=table[["J","F","JF"]].mean().to_dict()
            errors.extend(abs(table[["J","F"]].mean().values-means))
            worst=int(table.JF.idxmin())
            objects.append(dict(seq=seq,obj=obj,count=len(rows),absent=int(table.absent.sum()),worst=rows[worst]["frame"],
                                worst_JF=rows[worst]["JF"],**scores))
            for phase,ii in zip(["early","middle","late"],np.array_split(np.arange(len(rows)),3)):
                thirds.append(dict(seq=seq,obj=obj,phase=phase,n=len(ii),**table.iloc[ii][["J","F","JF"]].mean().to_dict()))
            fig,ax=plt.subplots(figsize=(6,2.8))
            ax.plot(range(1,len(rows)+1),table.J,label="Region J")
            ax.plot(range(1,len(rows)+1),table.F,label="Contour F")
            ax.set(xlabel="Frame after initialization",ylabel="Score",ylim=(-.02,1.02),title=name)
            ax.legend();fig.tight_layout();fig.savefig(PLOTS/(name+"_scores.png"));plt.close(fig)
            panels=[]
            for i,tag in [(0,"early"),(len(rows)//2,"middle"),(len(rows)-1,"late"),(worst,"min J&F")]:
                panels.append(overlay(images[i+1],labels[i+1],predictions[i],obj,
                            f"{name} {indices[i]} {tag}   J {rows[i]['J']:.3f}   F {rows[i]['F']:.3f}"))
            sheet=Image.new("RGB",(panels[0].width*2,panels[0].height*2))
            for i,p in enumerate(panels):sheet.paste(p,((i%2)*p.width,(i//2)*p.height))
            sheet.save(PLOTS/(name+"_overlay.jpg"))
    check({p.name for p in folder.iterdir()}==expected,"unexpected full-run artifacts")
    check((BASE/"pilot/cpu/summary.json").is_file(),"pilot missing")
    frame=pd.DataFrame(frames); obj=pd.DataFrame(objects)
    check(len(frame)==343 and len(obj)==5 and not frame.duplicated(["seq","obj","frame"]).any(),"coverage")
    metrics=["J","F","JF"]
    videos=obj.groupby("seq",sort=False)[metrics].mean()
    errors.extend(abs(videos[["J","F"]].values-np.array([v["macro_JF"] for v in saved["videos"]])).ravel())
    errors.extend(abs(videos[["J","F"]].mean().values-saved["macro_JF"]))
    difference=float(np.max(errors))
    check(difference<1e-12,"metric discrepancy")
    size=sum((folder/n).stat().st_size for n in expected-{"summary.json"})
    check(size==saved["result_bytes"],"record size discrepancy")
    frame.to_csv(out/"frames.csv",index=False);obj.to_csv(out/"objects.csv",index=False)
    videos.to_csv(out/"videos.csv");pd.DataFrame(thirds).to_csv(out/"thirds.csv",index=False)
    report=dict(comparisons=len(frame),absent=int(frame.absent.sum()),empty=int(frame["empty"].sum()),max_abs_error=difference,
                video_macro=videos.mean().to_dict(),object_macro=obj[metrics].mean().to_dict(),
                frame_weighted=frame[metrics].mean().to_dict(),wall_s=saved["wall_s"],
                peak_bytes=saved["peak_bytes"],result_bytes=size)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=="__main__":
    main()


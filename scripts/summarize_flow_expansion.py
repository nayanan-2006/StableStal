"""Final coverage/candidate inventory; refuse partial caches or incomplete evaluation."""
from collections import Counter
import json
from pathlib import Path
import pandas as pd
from src.preprocessing.expanded_flow import FlowStore,OUT,ROOT


def main():
    sources=[]
    for split in ("train","validation"):
        store=FlowStore(split)
        for sid,row in store.sources.items():
            if row["split"]!=split:continue
            n=row["frame_count"]-1
            counts=Counter();size=0
            for k in range(1,n+1):
                compact,legacy,_=store.location(sid,k)
                if compact.exists():kind,path="compact",compact
                elif legacy.exists():kind,path="native",legacy
                else:raise FileNotFoundError(f"{sid}:{k}")
                counts[kind]+=1;size+=path.stat().st_size
            cand={name:json.loads((OUT/"candidates"/f"{sid}_{name}.json").read_text())["cuts"] for name in ("content","adaptive")}
            sources.append(dict(source=sid,split=split,expected=n,compact=counts["compact"],native=counts["native"],
                                bytes=size,**cand))
    original=sum(r["expected"] for r in sources)
    agg=pd.read_csv(OUT/"aggregates.csv")
    whole=agg[agg.window=="whole"]
    for pop,total in (("original",2882),("stitched",1790)):
        records=whole[whole.population==pop]
        if len(records)!=2 or not (records.total==total).all() or records.unavailable.any():
            raise ValueError("Incomplete population")
    if original!=11619 or len(json.loads((OUT/"gradients.json").read_text()))!=6:
        raise ValueError("Incomplete evidence")
    summary=dict(sources=sources,original_pairs=original,
                 count_compact=sum(s["compact"] for s in sources),count_native=sum(s["native"] for s in sources),
                 bytes=sum(s["bytes"] for s in sources))
    # Regression on all previously scored eligible pairs; reference files remain untouched.
    short=pd.read_csv(OUT.parent/"pairs.csv")
    short=short[(short.policy=="oracle") & (short.status=="eligible")]
    full=pd.concat([pd.read_csv(p) for p in (OUT/"evaluation").glob("validation_*.csv")])
    matched=short.merge(full,left_on=["video","previous","current"],right_on=["source","previous","current"],validate="one_to_one")
    if len(matched)!=len(short):
        raise ValueError("Phase 11A alignment failure")
    differences={m:float((matched[m+"_x"]-matched[m+"_y"]).abs().max()) for m in ("continuous","oracle","detector","soft")}
    if max(differences.values())>1e-12 or (matched.valid-matched.valid_fraction).abs().max()>1e-12:
        raise ValueError("Frozen short-window metric disagreement")
    summary["short_window_regression"]=dict(matched=len(matched),maximum_errors=differences)
    (OUT/"coverage.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()

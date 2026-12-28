"""Summarize saved probes without repeating model execution."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path("outputs/metrics/boundary_loss")


def main():
    results=json.loads((OUT/"gradients.json").read_text())
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    keys=[]
    for ax,group in zip(axes,("gate","readout")):
        for rec in results["records"]:
            stats=rec[group]
            rows.append(dict(source=rec["source"],group=group,eligible=sum(rec["eligible"]),
                             kl_norm=stats["norm"][0],temp_norm=stats["norm"][1],boundary_norm=stats["norm"][2],
                             ratio_b=stats["ratio_b"],ratio_t=stats["ratio_t"],cos_kb=stats["cos_kb"],
                             cos_kt=stats["cos_kt"],cos_tb=stats["cos_tb"]))
            if group=="gate": keys.extend(tuple(k) for k,ok in zip(rec["keys"],rec["eligible"]) if ok)
        table=pd.DataFrame([r for r in rows if r["group"]==group]).set_index("source")
        table[["ratio_b","ratio_t"]].plot.bar(ax=ax)
        ax.set_title(group)
        ax.set_ylabel("Unweighted gradient norm / KL norm")
        ax.set_yscale("symlog",linthresh=.01)
    fig.tight_layout()
    dest=Path("outputs/plots/boundary_loss")
    dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/"gradient_ratios.png",dpi=140)
    pd.DataFrame(rows).to_csv(OUT/"gradients.csv",index=False)
    coverage=pd.read_csv("outputs/metrics/boundary_supervision/expanded/sources.csv")
    print(dict(unique=len(set(keys)),occurrences=len(keys),uniform_source_rate=coverage.rate.mean(),
               uniform_frame_rate=coverage.accepted.sum()/coverage.total.sum()))
    print(pd.DataFrame(rows).to_string(index=False))
    print(results["step"],results["seconds"],results["peak_bytes"])


if __name__=="__main__":
    main()

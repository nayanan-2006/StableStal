"""Inventory existing candidates and screen the training originals using unchanged defaults."""
import json
from pathlib import Path
from src.cut_detection.shot_detector import detect
from src.preprocessing.dataset_manifest import ROOT,MANIFEST


def main():
    out=ROOT/"outputs/metrics/temporal_consistency/expanded/candidates"
    out.mkdir(parents=True,exist_ok=True)
    for row in json.loads(MANIFEST.read_text()):
        sid=row["source_id"]
        for method in ("adaptive","content"):
            dest=out/f"{sid}_{method}.json"
            prior=ROOT/f"outputs/metrics/shot_detection/{sid}/{method}/boundaries.json"
            if not dest.exists():
                result=json.loads(prior.read_text()) if prior.is_file() else detect(ROOT/row["source"],sid,method,expected_count=row["frame_count"]).summary
                dest.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

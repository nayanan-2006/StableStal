"""Report validated local sources; never substitute generated images for real labels."""
import json
from collections import Counter

from src.preprocessing.dataset_manifest import MANIFEST, ROOT
from src.preprocessing.saliency_dataset import SaliencyDataset


def main():
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    print("Sources by official split:", dict(Counter(r["split"] for r in rows)))
    print("Indexed frames:", sum(r["frame_count"] for r in rows))
    print("Usable density pairs:", sum(r["valid_pairs"] for r in rows if r["status"] == "valid"))
    for field in ("missing_density", "missing_fixation"):
        print(field, sum(r[field] for r in rows))
    for field in ("resolution", "annotation_resolution", "frame_count"):
        print(field, "histogram:", dict(Counter(str(r[field]) for r in rows)))
    for row in rows:
        if row["errors"]:
            print("Excluded", row["source_id"], row["errors"])
    for split in ("train", "validation"):
        ds = SaliencyDataset(ROOT, rows, split)
        if not ds.sources:
            print(f"No validated {split} data; no visualization generated")
            continue
        import matplotlib.pyplot as plt
        source = next(iter(ds.sources))
        clip = ds.clip(source, length=min(3, ds.sources[source]["frame_count"]))
        fig, axes = plt.subplots(len(clip), 4, squeeze=False, figsize=(12, 3 * len(clip)))
        for sample, (rgb, density, overlay, fixation) in zip(clip, axes):
            rgb.imshow(sample["rgb"])
            rgb.set_title(f"DHF1K {source} / {sample['index']}")
            density.imshow(sample["density"], cmap="gray")
            density.set_title("Ground truth")
            overlay.imshow(sample["rgb"])
            overlay.imshow(sample["density"], cmap="inferno", alpha=0.45)
            overlay.set_title("Overlay")
            if sample["fixation"] is not None:
                fixation.imshow(sample["fixation"], cmap="gray", interpolation="nearest")
            fixation.set_title("Fixation points")
            for ax in (rgb, density, overlay, fixation):
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(ROOT / f"outputs/plots/DHF1K_{split}_{source}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()


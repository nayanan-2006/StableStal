"""Build a deterministic manifest from an inspected, source-level inventory."""
import argparse
import json
from pathlib import Path

from src.preprocessing.dataset_manifest import MANIFEST, RAW, ROOT, build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, help="JSON array of inspected source records")
    args = parser.parse_args()
    (ROOT / RAW).mkdir(parents=True, exist_ok=True)
    if not args.inventory and any((ROOT / RAW).iterdir()):
        parser.error("Inspect raw files and supply --inventory; refusing to ignore files")
    specs = json.loads(args.inventory.read_text(encoding="utf-8-sig")) if args.inventory else []
    rows = build_manifest(ROOT, specs)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    excluded = sum(r["status"] == "excluded" for r in rows)
    print(f"{len(rows)} sources, {excluded} exclusions: {MANIFEST}")
    return int(bool(excluded))


if __name__ == "__main__":
    raise SystemExit(main())

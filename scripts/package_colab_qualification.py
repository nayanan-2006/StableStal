"""Build a private, reproducible qualification ZIP; no data or cloud access."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "models/baseline/unisal"
RUN = UP / "training_runs/pretrained_unisal"
DEST = ROOT / "outputs/colab/stablesal-qualification.zip"


def main():
    files = [ROOT / name for name in (
        "scripts/check_gpu_readiness.py", "src/saliency/unisal_baseline.py",
        "src/saliency/cut_aware_state.py", "src/saliency/cut_gate.py",
        "src/losses/boundary_alignment.py", "requirements-gpu.txt")]
    files += [UP / "LICENSE", UP / "README.md", *sorted((UP/"unisal").rglob("*.py"))]
    files += [RUN/name for name in ("UNISAL.json","DHF1KDataset.json","weights_best.pth")]
    # Regular packages avoid collisions with third-party scripts/src namespaces.
    files += [p.parent/"__init__.py" for p in files[:5] if (p.parent/"__init__.py").exists()]
    files.append(ROOT/"src/__init__.py")
    DEST.parent.mkdir(parents=True,exist_ok=True)
    tmp=DEST.with_suffix(".partial")
    with ZipFile(tmp,"w") as z:
        for p in sorted(set(files)):
            z.writestr(ZipInfo(p.relative_to(ROOT).as_posix()),p.read_bytes())
    tmp.replace(DEST)
    checksum=hashlib.sha256(DEST.read_bytes()).hexdigest()
    DEST.with_suffix(".sha256").write_text(f"{checksum}  {DEST.name}\n")
    print(DEST,DEST.stat().st_size,checksum)


if __name__=="__main__":
    main()

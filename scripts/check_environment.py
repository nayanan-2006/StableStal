"""Check the local CPU development environment without downloading anything."""
import sys
import shutil
import subprocess
from importlib import import_module, metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib",
    "opencv-python": "cv2", "scenedetect": "scenedetect", "gradio": "gradio",
    "pytest": "pytest", "tqdm": "tqdm", "pyyaml": "yaml",
}
DIRECTORIES = """
configs data/raw data/processed data/cut_dataset data/cache/optical_flow
data/cache/sam_masks models/baseline models/stablesal models/checkpoints
src/preprocessing src/saliency src/cut_detection src/reframing src/losses
src/training src/evaluation src/optimization scripts notebooks tests demo
outputs/videos outputs/heatmaps outputs/plots outputs/metrics docs
""".split()


def main():
    errors = []
    print("Python:", sys.version, sys.executable)
    if sys.version_info[:2] != (3, 11):
        errors.append("Expected Python 3.11")
    if Path(sys.prefix).resolve() != ROOT / ".venv" or sys.prefix == sys.base_prefix:
        errors.append("Expected the repository virtual environment")

    for distribution, module in MODULES.items():
        try:
            import_module(module)
            print(distribution, metadata.version(distribution))
        except Exception as exc:
            errors.append(f"{distribution}: {exc}")

    for name in ("ffmpeg", "ffprobe"):
        try:
            path = shutil.which(name)
            if not path:
                raise FileNotFoundError("not on PATH")
            result = subprocess.run([path, "-version"], check=True, capture_output=True,
                                    text=True, errors="replace", timeout=15)
            print(result.stdout.splitlines()[0], path)
        except (OSError, subprocess.SubprocessError, IndexError) as exc:
            errors.append(f"{name}: {exc}")

    errors.extend(f"Missing directory: {d}" for d in DIRECTORIES if not (ROOT / d).is_dir())
    try:
        import yaml
        config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not config.get("paths"):
            errors.append("Expected a configuration mapping with paths")
    except Exception as exc:
        errors.append(f"Configuration: {exc}")

    for error in errors:
        print("FAIL:", error)
    print(f"{len(errors)} failed checks")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

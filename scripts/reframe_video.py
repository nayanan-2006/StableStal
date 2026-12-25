import argparse
import json
from dataclasses import asdict

from src.reframing.pipeline import reframe


def main():
    parser = argparse.ArgumentParser(description="Centre-crop a CFR MP4 without overwriting files.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    args = parser.parse_args()

    def report(n, total):
        if n == total or n % 50 == 0:
            print(f"Encoded {n}/{total} frames")

    try:
        result = reframe(args.input, args.output, args.width, args.height, report)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot reframe: {exc}\n")
    print(json.dumps(asdict(result), default=str, indent=2))


if __name__ == "__main__":
    main()

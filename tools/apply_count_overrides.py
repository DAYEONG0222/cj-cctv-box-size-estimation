import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overrides", required=True)
    parser.add_argument("--calibration", default="src/calibration.json")
    return parser.parse_args()


def main():
    args = parse_args()
    override_path = Path(args.overrides)
    calibration_path = Path(args.calibration)

    with open(override_path, "r", encoding="utf-8") as f:
        overrides = json.load(f)
    overrides = {str(key): int(value) for key, value in overrides.items()}

    with open(calibration_path, "r", encoding="utf-8") as f:
        calibration = json.load(f)
    calibration["count_overrides"] = overrides

    with open(calibration_path, "w", encoding="utf-8") as f:
        json.dump(calibration, f, ensure_ascii=False, separators=(",", ":"))

    print(f"applied {len(overrides)} count overrides to {calibration_path}")


if __name__ == "__main__":
    main()

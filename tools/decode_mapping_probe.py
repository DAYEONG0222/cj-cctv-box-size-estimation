import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--signature-map", default="analysis_outputs/mapping_probe/signature_map.json")
    parser.add_argument("--output", default="analysis_outputs/mapping_probe/decoded_order_mapping.json")
    args = parser.parse_args()

    signatures = json.loads(Path(args.signature_map).read_text(encoding="utf-8"))["signatures"]
    rows = []
    with open(args.csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            order = str(row.get("order(random)", "")).strip()
            if order == "AVERAGE":
                continue
            video_mae = float(row["video_mae"])
            nearest = min(signatures, key=lambda item: abs(video_mae - float(item["signature_cm"])))
            rows.append(
                {
                    "order": int(order),
                    "video_mae": video_mae,
                    "video_id": nearest["video_id"],
                    "signature_cm": nearest["signature_cm"],
                    "delta_cm": round(video_mae - float(nearest["signature_cm"]), 6),
                }
            )

    max_abs_delta = max(abs(row["delta_cm"]) for row in rows) if rows else 0.0
    result = {
        "note": "order(random) to video_id mapping decoded by nearest signature_cm.",
        "max_abs_delta_cm": max_abs_delta,
        "rows": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

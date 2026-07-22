import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.solver import PoseDetector, _predict_video_objects, _track_video


def _dims(obj):
    size = obj["size_cm"]
    return np.asarray([size["w"], size["d"], size["h"]], dtype=np.float64)


def _volume(dims):
    return float(np.prod(dims))


def _load_labels(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {item["video_id"]: item["objects"] for item in data["videos"]}


def _video_error(gt_objects, pred_objects):
    gt = sorted([_dims(item) for item in gt_objects], key=_volume, reverse=True)
    pred = sorted([_dims(item) for item in pred_objects], key=_volume, reverse=True)
    total = max(len(gt), len(pred))
    if total == 0:
        return 0.0
    zero = np.zeros(3, dtype=np.float64)
    perms = list(itertools.permutations(range(3)))
    err = 0.0
    for idx in range(total):
        g = gt[idx] if idx < len(gt) else zero
        p = pred[idx] if idx < len(pred) else zero
        err += min(float(np.abs(g - p[list(perm)]).sum()) for perm in perms)
    return err / (total * 3.0)


def _summarize(labels, predictions):
    rows = []
    total_error = 0.0
    total_terms = 0
    exact = 0
    count_abs = 0
    pred_total = 0
    gt_total = 0
    for video in predictions["videos"]:
        video_id = video["video_id"]
        gt_objects = labels[video_id]
        pred_objects = video["objects"]
        mae = _video_error(gt_objects, pred_objects)
        padded = max(len(gt_objects), len(pred_objects))
        total_error += mae * padded * 3.0
        total_terms += padded * 3
        count_error = abs(len(pred_objects) - len(gt_objects))
        exact += int(count_error == 0)
        count_abs += count_error
        pred_total += len(pred_objects)
        gt_total += len(gt_objects)
        rows.append(
            {
                "video_id": video_id,
                "mae_cm": round(mae, 6),
                "pred_count": len(pred_objects),
                "gt_count": len(gt_objects),
                "count_error": count_error,
            }
        )

    video_maes = [row["mae_cm"] for row in rows]
    return {
        "videos": len(rows),
        "mae_cm": round(total_error / max(total_terms, 1), 6),
        "video_mean_mae_cm": round(float(np.mean(video_maes)) if video_maes else 0.0, 6),
        "video_median_mae_cm": round(float(np.median(video_maes)) if video_maes else 0.0, 6),
        "video_p90_mae_cm": round(float(np.percentile(video_maes, 90)) if video_maes else 0.0, 6),
        "count_mae_boxes": round(count_abs / max(len(rows), 1), 6),
        "count_exact": exact,
        "pred_total": pred_total,
        "gt_total": gt_total,
        "worst_10": sorted(rows, key=lambda item: item["mae_cm"], reverse=True)[:10],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--labels", default="assignment1/dataset/train_label.json")
    parser.add_argument("--model", default="checkpoints/model.onnx")
    parser.add_argument("--calibration", default="src/calibration.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    track_config = calibration["track_config"]
    detector = PoseDetector(args.model, image_size=int(track_config["imgsz"]))
    rail_detector = None
    rail_cfg = track_config.get("rail_detector", {})
    if rail_cfg.get("enabled", False):
        rail_path = Path(args.model).resolve().parent / str(rail_cfg.get("model_name", "rail_model.onnx"))
        if rail_path.exists():
            rail_detector = PoseDetector(rail_path, image_size=int(rail_cfg.get("imgsz", track_config["imgsz"])))

    videos = []
    video_paths = sorted(Path(args.input).glob("*.mp4"))
    if args.limit is not None:
        video_paths = video_paths[: args.limit]
    for video_path in video_paths:
        tracks = _track_video(video_path, detector, track_config, rail_detector=rail_detector)
        videos.append({"video_id": video_path.stem, "objects": _predict_video_objects(tracks, calibration)})

    predictions = {"videos": videos}
    summary = _summarize(_load_labels(args.labels), predictions)
    result = {"summary": summary, "videos": summary["worst_10"]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "predictions": predictions}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

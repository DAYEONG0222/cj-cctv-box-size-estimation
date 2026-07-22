import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_pipeline import _dims, _load_labels, _summarize, _volume
from src.solver import (
    PoseDetector,
    _attach_rail_features,
    _fit_rail_model_from_detector,
    _predict_video_objects,
    _selected_tracks,
    _size_features,
)


def _sample_indices(frame_count, samples):
    if frame_count <= 1:
        return [0]
    if samples <= 1:
        return [0]
    return sorted(set(int(round(x)) for x in np.linspace(0, frame_count - 1, samples)))


def _median_rail_model(models):
    if not models:
        return None
    left = np.asarray([item["left"] for item in models], dtype=np.float64)
    right = np.asarray([item["right"] for item in models], dtype=np.float64)
    return {
        "left": tuple(np.median(left, axis=0).tolist()),
        "right": tuple(np.median(right, axis=0).tolist()),
        "source": "rail_pose_median",
    }


def _detect_video_rail(video_path, frame_count, detector, config, samples):
    cap = cv2.VideoCapture(str(video_path))
    models = []
    for frame_idx in _sample_indices(frame_count, samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        model = _fit_rail_model_from_detector(frame, detector, config)
        if model is not None:
            models.append(model)
    cap.release()
    return _median_rail_model(models), len(models)


def _attach_pose_rail(videos, input_dir, detector, config, samples):
    output = copy.deepcopy(videos)
    hits = 0
    for video in output:
        video_path = Path(input_dir) / f"{video['video_id']}.mp4"
        model, found = _detect_video_rail(video_path, int(video["frame_count"]), detector, config, samples)
        if model is None:
            continue
        hits += int(found > 0)
        for track in video["tracks"]:
            _attach_rail_features(track["obs"], model)
    return output, hits


def _physical_estimate(track):
    w = float(track.get("median_top_w_cm", 0.0) or track.get("best_top_w_cm", 0.0))
    d = float(track.get("median_top_d_cm", 0.0) or track.get("best_top_d_cm", 0.0))
    h = float(track.get("median_height_cm", 0.0) or track.get("best_height_cm", 0.0))
    if h <= 1.0:
        h = float(track.get("median_boxh_cm", 0.0) or track.get("best_boxh_cm", 0.0))
    estimate = np.asarray([w, d, h], dtype=np.float64)
    if not np.all(np.isfinite(estimate)) or float(np.min(estimate)) <= 1.0:
        estimate = np.sort(np.maximum(estimate, 1.0))
    return estimate


def _match_dims_to_physical_axes(dims, estimate):
    dims = np.asarray(dims, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    best = None
    for perm in itertools.permutations(range(3)):
        candidate = dims[list(perm)]
        score = float(np.mean(np.abs(candidate - estimate)))
        if best is None or score < best[0]:
            best = (score, candidate)
    return best[1]


def _train_size_model(videos, labels, calibration, alpha):
    rows = []
    targets = []
    for video in videos:
        selected = _selected_tracks(video, calibration)
        selected.sort(key=lambda item: item["proxy_vol"], reverse=True)
        gt = sorted([_dims(item) for item in labels[video["video_id"]]], key=_volume, reverse=True)
        for track, dims in zip(selected, gt):
            rows.append(_size_features(track, video))
            targets.append(_match_dims_to_physical_axes(dims, _physical_estimate(track)))

    x = np.asarray(rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    xs = (x - mean) / scale
    y_mean = y.mean(axis=0)
    centered = y - y_mean
    regularizer = float(alpha) * np.eye(xs.shape[1], dtype=np.float64)
    coef = np.linalg.solve(xs.T @ xs + regularizer, xs.T @ centered).T
    model = {
        "type": "linear_ridge_rail_pose_physical_axes",
        "feature_count": int(xs.shape[1]),
        "alpha": float(alpha),
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "coef": coef.tolist(),
        "intercept": y_mean.tolist(),
    }
    templates = sorted((np.asarray(item, dtype=np.float64) for item in targets), key=_volume, reverse=True)
    return model, [[round(float(v), 3) for v in item] for item in templates]


def _predict_all(videos, calibration):
    return {
        "videos": [
            {"video_id": video["video_id"], "objects": _predict_video_objects(video, calibration)}
            for video in videos
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", default="analysis_outputs/train_tracks_rail.json")
    parser.add_argument("--input", default="assignment1/dataset/train")
    parser.add_argument("--labels", default="assignment1/dataset/train_label.json")
    parser.add_argument("--calibration", default="src/calibration.json")
    parser.add_argument("--rail-model", default="checkpoints/rail_model.onnx")
    parser.add_argument("--cache-output", default="analysis_outputs/train_tracks_rail_pose.json")
    parser.add_argument("--output-calibration", default="analysis_outputs/calibration_rail_pose.json")
    parser.add_argument("--report", default="analysis_outputs/train_rail_pose_recalibration.json")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--blend-alpha", type=float, default=0.45)
    parser.add_argument("--write-calibration", default=None)
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    labels = _load_labels(args.labels)
    tracks_data = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
    videos = tracks_data["videos"]
    rail_cfg = calibration["track_config"].get("rail_detector", {})
    rail_detector = PoseDetector(args.rail_model, image_size=int(rail_cfg.get("imgsz", 640)))

    pose_videos, rail_hits = _attach_pose_rail(
        videos, args.input, rail_detector, calibration["track_config"], args.samples
    )
    model, templates = _train_size_model(pose_videos, labels, calibration, args.alpha)
    updated = copy.deepcopy(calibration)
    updated["size_model"] = model
    updated["blend_alpha"] = float(args.blend_alpha)
    updated["template_dims"] = templates
    updated["notes"] = (
        "rail keypoint model estimates conveyor boundaries; w/d are split by "
        "top-face axis alignment to rail normal/direction, h uses top-face to "
        "bbox-bottom height proxy, and GT dimensions are permutation-matched to "
        "those physical axes before ridge calibration."
    )

    predictions = _predict_all(pose_videos, updated)
    summary = _summarize(labels, predictions)
    report = {
        "summary": summary,
        "rail_pose_video_hits": rail_hits,
        "rail_pose_video_total": len(pose_videos),
        "training_rows": len(model["scaler_mean"]) and sum(
            min(len(_selected_tracks(video, calibration)), len(labels[video["video_id"]])) for video in pose_videos
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    Path(args.cache_output).write_text(
        json.dumps({"config": calibration["track_config"], "videos": pose_videos}, ensure_ascii=False),
        encoding="utf-8",
    )
    Path(args.output_calibration).write_text(
        json.dumps(updated, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_calibration:
        Path(args.write_calibration).write_text(
            json.dumps(updated, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

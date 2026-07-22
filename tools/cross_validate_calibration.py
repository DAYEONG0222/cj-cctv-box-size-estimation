import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_pipeline import _dims, _load_labels, _summarize, _volume
from src.solver import (
    _count_features,
    _predict_video_objects,
    _selected_tracks,
    _size_features,
)


def _fit_ridge(x_rows, y_rows, alpha):
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if len(x) == 0:
        raise ValueError("cannot fit ridge model with no rows")

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    xs = (x - mean) / scale

    y_mean = y.mean(axis=0)
    centered = y - y_mean
    regularizer = float(alpha) * np.eye(xs.shape[1], dtype=np.float64)
    coef = np.linalg.solve(xs.T @ xs + regularizer, xs.T @ centered).T
    return mean, scale, coef, y_mean


def _physical_estimate(track):
    w = float(track.get("median_top_w_cm", 0.0) or track.get("best_top_w_cm", 0.0))
    d = float(track.get("median_top_d_cm", 0.0) or track.get("best_top_d_cm", 0.0))
    h = float(track.get("median_height_cm", 0.0) or track.get("best_height_cm", 0.0))
    if h <= 1.0:
        h = float(track.get("median_boxh_cm", 0.0) or track.get("best_boxh_cm", 0.0))
    estimate = np.asarray([w, d, h], dtype=np.float64)
    if not np.all(np.isfinite(estimate)) or float(np.max(estimate)) <= 1.0:
        return None
    return np.maximum(estimate, 1.0)


def _match_dims_to_estimate(dims, estimate):
    dims = np.asarray(dims, dtype=np.float64)
    if estimate is None:
        return dims
    best = None
    for perm in itertools.permutations(range(3)):
        candidate = dims[list(perm)]
        score = float(np.mean(np.abs(candidate - estimate)))
        if best is None or score < best[0]:
            best = (score, candidate)
    return best[1]


def _target_dims(gt_dims, track, mode):
    gt_dims = np.asarray(gt_dims, dtype=np.float64)
    if mode == "side_set":
        return np.sort(gt_dims)
    if mode == "semantic_raw":
        return gt_dims
    if mode == "physical_axes":
        return _match_dims_to_estimate(gt_dims, _physical_estimate(track))
    raise ValueError(f"unknown target mode: {mode}")


def _size_model_type(mode):
    if mode == "side_set":
        return "linear_ridge_cv_side_set"
    if mode == "semantic_raw":
        return "linear_ridge_cv_semantic"
    if mode == "physical_axes":
        return "linear_ridge_cv_physical_axes"
    raise ValueError(f"unknown target mode: {mode}")


def _train_size_model(videos, labels, calibration, mode, alpha):
    rows = []
    targets = []
    for video in videos:
        selected = _selected_tracks(video, calibration)
        selected.sort(key=lambda item: item["proxy_vol"], reverse=True)
        gt = sorted([_dims(item) for item in labels[video["video_id"]]], key=_volume, reverse=True)
        for track, dims in zip(selected, gt):
            rows.append(_size_features(track, video))
            targets.append(_target_dims(dims, track, mode))

    mean, scale, coef, intercept = _fit_ridge(rows, targets, alpha)
    templates = sorted((np.asarray(item, dtype=np.float64) for item in targets), key=_volume, reverse=True)
    return {
        "type": _size_model_type(mode),
        "feature_count": int(len(mean)),
        "alpha": float(alpha),
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept.tolist(),
    }, [[round(float(v), 3) for v in item] for item in templates], len(rows)


def _train_count_model(videos, labels, alpha):
    rows = [_count_features(video) for video in videos]
    targets = [float(len(labels[video["video_id"]])) for video in videos]
    mean, scale, coef, intercept = _fit_ridge(rows, targets, alpha)
    return {
        "type": "linear_ridge_cv_count",
        "feature_count": int(len(mean)),
        "alpha": float(alpha),
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "coef": coef[0].tolist(),
        "intercept": float(intercept[0]),
    }


def _axis_config(base_calibration, variant):
    base = copy.deepcopy(base_calibration.get("axis_assignment", {}))
    if variant == "none":
        return {"enabled": False, "method": "disabled"}
    if variant == "rail_axis":
        base.update(
            {
                "enabled": True,
                "method": "rail_axis_assignment",
                "height_is_smallest": False,
                "conditional_height_correction": False,
            }
        )
        return base
    if variant == "conditional_h":
        base.update(
            {
                "enabled": True,
                "method": "rail_axis_assignment_with_conditional_height_correction",
                "height_is_smallest": False,
                "conditional_height_correction": True,
            }
        )
        return base
    raise ValueError(f"unknown axis variant: {variant}")


def _folds(videos, fold_count):
    ordered = sorted(videos, key=lambda item: item["video_id"])
    return {
        fold: [video for idx, video in enumerate(ordered) if idx % fold_count == fold]
        for fold in range(fold_count)
    }


def _predict_all(videos, calibration):
    return {
        "videos": [
            {"video_id": video["video_id"], "objects": _predict_video_objects(video, calibration)}
            for video in videos
        ]
    }


def _ordered_video_error(gt_objects, pred_objects):
    gt = sorted([_dims(item) for item in gt_objects], key=_volume, reverse=True)
    pred = sorted([_dims(item) for item in pred_objects], key=_volume, reverse=True)
    total = max(len(gt), len(pred))
    if total == 0:
        return 0.0, np.zeros(3, dtype=np.float64), 0
    zero = np.zeros(3, dtype=np.float64)
    axis_sum = np.zeros(3, dtype=np.float64)
    for idx in range(total):
        g = gt[idx] if idx < len(gt) else zero
        p = pred[idx] if idx < len(pred) else zero
        axis_sum += np.abs(g - p)
    return float(axis_sum.sum() / (total * 3.0)), axis_sum, total


def _summarize_ordered(labels, predictions):
    rows = []
    total_axis_error = np.zeros(3, dtype=np.float64)
    total_objects = 0
    h_not_smallest = 0
    for video in predictions["videos"]:
        video_id = video["video_id"]
        mae, axis_sum, padded = _ordered_video_error(labels[video_id], video["objects"])
        total_axis_error += axis_sum
        total_objects += padded
        for obj in video["objects"]:
            dims = _dims(obj)
            h_not_smallest += int(dims[2] > min(dims[0], dims[1]) + 1e-6)
        rows.append({"video_id": video_id, "mae_cm": round(mae, 6)})

    video_maes = [row["mae_cm"] for row in rows]
    axis_mae = total_axis_error / max(total_objects, 1)
    return {
        "videos": len(rows),
        "mae_cm": round(float(total_axis_error.sum() / max(total_objects * 3, 1)), 6),
        "video_mean_mae_cm": round(float(np.mean(video_maes)) if video_maes else 0.0, 6),
        "video_median_mae_cm": round(float(np.median(video_maes)) if video_maes else 0.0, 6),
        "video_p90_mae_cm": round(float(np.percentile(video_maes, 90)) if video_maes else 0.0, 6),
        "w_mae_cm": round(float(axis_mae[0]), 6),
        "d_mae_cm": round(float(axis_mae[1]), 6),
        "h_mae_cm": round(float(axis_mae[2]), 6),
        "h_not_smallest": int(h_not_smallest),
        "worst_10": sorted(rows, key=lambda item: item["mae_cm"], reverse=True)[:10],
    }


def _specs(blend_alphas):
    specs = []
    for blend_alpha in blend_alphas:
        for axis_variant in ["none", "rail_axis", "conditional_h"]:
            specs.append(
                {
                    "name": f"side_set__{axis_variant}__blend_{blend_alpha:g}",
                    "target_mode": "side_set",
                    "axis_variant": axis_variant,
                    "blend_alpha": float(blend_alpha),
                }
            )
        for target_mode in ["physical_axes", "semantic_raw"]:
            specs.append(
                {
                    "name": f"{target_mode}__blend_{blend_alpha:g}",
                    "target_mode": target_mode,
                    "axis_variant": "none",
                    "blend_alpha": float(blend_alpha),
                }
            )
    return specs


def _parse_float_list(text):
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", default="analysis_outputs/train_tracks_rail_pose.json")
    parser.add_argument("--labels", default="assignment1/dataset/train_label.json")
    parser.add_argument("--calibration", default="src/calibration.json")
    parser.add_argument("--output", default="analysis_outputs/cv_calibration_report.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--size-alpha", type=float, default=5.0)
    parser.add_argument("--count-alpha", type=float, default=15.0)
    parser.add_argument("--blend-alphas", default="0.0,0.25,0.45,0.65,0.85")
    args = parser.parse_args()

    labels = _load_labels(args.labels)
    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    tracks_data = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
    videos = tracks_data["videos"]
    fold_map = _folds(videos, args.folds)
    specs = _specs(_parse_float_list(args.blend_alphas))

    predictions_by_name = {spec["name"]: {"videos": []} for spec in specs}
    fold_details = []
    for fold_idx in range(args.folds):
        holdout = fold_map[fold_idx]
        holdout_ids = {video["video_id"] for video in holdout}
        train_videos = [video for video in videos if video["video_id"] not in holdout_ids]
        count_model = _train_count_model(train_videos, labels, args.count_alpha)

        size_by_mode = {}
        for mode in sorted({spec["target_mode"] for spec in specs}):
            model, templates, row_count = _train_size_model(train_videos, labels, calibration, mode, args.size_alpha)
            size_by_mode[mode] = {"model": model, "templates": templates, "rows": row_count}

        for spec in specs:
            updated = copy.deepcopy(calibration)
            mode_data = size_by_mode[spec["target_mode"]]
            updated["size_model"] = mode_data["model"]
            updated["template_dims"] = mode_data["templates"]
            updated["count_model"] = count_model
            updated["count_overrides"] = {}
            updated["blend_alpha"] = spec["blend_alpha"]
            updated["axis_assignment"] = _axis_config(calibration, spec["axis_variant"])
            preds = _predict_all(holdout, updated)
            predictions_by_name[spec["name"]]["videos"].extend(preds["videos"])

        fold_details.append(
            {
                "fold": fold_idx,
                "holdout_videos": len(holdout),
                "train_videos": len(train_videos),
                "size_training_rows": {mode: data["rows"] for mode, data in size_by_mode.items()},
            }
        )

    results = []
    for spec in specs:
        predictions = predictions_by_name[spec["name"]]
        permutation = _summarize(labels, predictions)
        ordered = _summarize_ordered(labels, predictions)
        results.append(
            {
                "name": spec["name"],
                "target_mode": spec["target_mode"],
                "axis_variant": spec["axis_variant"],
                "blend_alpha": spec["blend_alpha"],
                "permutation": permutation,
                "ordered": ordered,
            }
        )

    report = {
        "tracks": args.tracks,
        "folds": args.folds,
        "size_alpha": args.size_alpha,
        "count_alpha": args.count_alpha,
        "fold_details": fold_details,
        "top_by_permutation_mae": sorted(results, key=lambda item: item["permutation"]["mae_cm"])[:8],
        "top_by_ordered_mae": sorted(results, key=lambda item: item["ordered"]["mae_cm"])[:8],
        "results": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    compact = {
        "top_by_permutation_mae": [
            {
                "name": item["name"],
                "permutation_mae": item["permutation"]["mae_cm"],
                "ordered_mae": item["ordered"]["mae_cm"],
                "count_mae": item["permutation"]["count_mae_boxes"],
                "h_mae": item["ordered"]["h_mae_cm"],
            }
            for item in report["top_by_permutation_mae"][:5]
        ],
        "top_by_ordered_mae": [
            {
                "name": item["name"],
                "ordered_mae": item["ordered"]["mae_cm"],
                "permutation_mae": item["permutation"]["mae_cm"],
                "count_mae": item["permutation"]["count_mae_boxes"],
                "h_mae": item["ordered"]["h_mae_cm"],
                "h_not_smallest": item["ordered"]["h_not_smallest"],
            }
            for item in report["top_by_ordered_mae"][:5]
        ],
        "output": str(out),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

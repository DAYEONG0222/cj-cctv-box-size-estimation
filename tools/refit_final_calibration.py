import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from cross_validate_calibration import _axis_config, _summarize_ordered, _train_count_model, _train_size_model
from evaluate_pipeline import _load_labels, _summarize
from src.solver import _predict_video_objects


def _predict_all(videos, calibration):
    return {
        "videos": [
            {"video_id": video["video_id"], "objects": _predict_video_objects(video, calibration)}
            for video in videos
        ]
    }


def _load_tracks(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["videos"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", default="analysis_outputs/train_tracks_rail_pose.json")
    parser.add_argument("--test-tracks", default="analysis_outputs/test_tracks_count_review.json")
    parser.add_argument("--labels", default="assignment1/dataset/train_label.json")
    parser.add_argument("--calibration", default="src/calibration.json")
    parser.add_argument("--target-mode", default="semantic_raw", choices=["side_set", "physical_axes", "semantic_raw"])
    parser.add_argument("--axis-variant", default="none", choices=["none", "rail_axis", "conditional_h"])
    parser.add_argument("--blend-alpha", type=float, default=0.65)
    parser.add_argument("--size-alpha", type=float, default=5.0)
    parser.add_argument("--count-alpha", type=float, default=15.0)
    parser.add_argument("--output-calibration", default="analysis_outputs/calibration_semantic_raw_cv.json")
    parser.add_argument("--write-calibration", default=None)
    parser.add_argument("--train-predictions", default="analysis_outputs/train_semantic_raw_cv_predictions.json")
    parser.add_argument("--result-output", default="analysis_outputs/test_semantic_raw_cv_result.json")
    parser.add_argument("--report", default="analysis_outputs/final_semantic_raw_cv_report.json")
    args = parser.parse_args()

    labels = _load_labels(args.labels)
    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    videos = _load_tracks(args.tracks)

    size_model, templates, size_rows = _train_size_model(
        videos, labels, calibration, args.target_mode, args.size_alpha
    )
    count_model = _train_count_model(videos, labels, args.count_alpha)

    updated = copy.deepcopy(calibration)
    updated["size_model"] = size_model
    updated["template_dims"] = templates
    updated["count_model"] = count_model
    updated["count_overrides"] = {}
    updated["blend_alpha"] = float(args.blend_alpha)
    updated["axis_assignment"] = _axis_config(calibration, args.axis_variant)
    updated["notes"] = (
        "Final calibration selected by video-level cross validation. "
        f"Target mode={args.target_mode}, axis={args.axis_variant}, blend_alpha={args.blend_alpha}. "
        "This avoids public test row fitting and trains only from the official train labels."
    )

    out_cal = Path(args.output_calibration)
    out_cal.parent.mkdir(parents=True, exist_ok=True)
    out_cal.write_text(json.dumps(updated, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    if args.write_calibration:
        Path(args.write_calibration).write_text(
            json.dumps(updated, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )

    train_predictions = _predict_all(videos, updated)
    Path(args.train_predictions).write_text(
        json.dumps(train_predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    permutation_summary = _summarize(labels, train_predictions)
    ordered_summary = _summarize_ordered(labels, train_predictions)

    test_videos = _load_tracks(args.test_tracks)
    test_predictions = _predict_all(test_videos, updated)
    Path(args.result_output).write_text(
        json.dumps(test_predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "target_mode": args.target_mode,
        "axis_variant": args.axis_variant,
        "blend_alpha": args.blend_alpha,
        "size_alpha": args.size_alpha,
        "count_alpha": args.count_alpha,
        "size_training_rows": size_rows,
        "train_permutation": permutation_summary,
        "train_ordered": ordered_summary,
        "test_videos": len(test_predictions["videos"]),
        "test_objects": sum(len(video["objects"]) for video in test_predictions["videos"]),
        "output_calibration": str(out_cal),
        "result_output": args.result_output,
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

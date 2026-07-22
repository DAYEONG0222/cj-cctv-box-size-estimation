import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.solver import (  # noqa: E402
    PoseDetector,
    _predicted_count,
    _selected_tracks,
    _track_video,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", default="analysis_outputs/count_review")
    parser.add_argument("--tracks_cache", default=None)
    parser.add_argument("--model", default="checkpoints/model.onnx")
    parser.add_argument("--calibration", default="src/calibration.json")
    parser.add_argument("--label_json", default=None)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--thumb_width", type=int, default=360)
    parser.add_argument("--max_videos", type=int, default=None)
    return parser.parse_args()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_labels(path):
    if not path:
        return {}
    data = read_json(Path(path))
    return {item["video_id"]: len(item["objects"]) for item in data["videos"]}


def load_or_build_tracks(input_dir, cache_path, calibration, model_path, max_videos):
    input_dir = Path(input_dir)
    video_paths = sorted(input_dir.glob("*.mp4"))
    if max_videos is not None:
        video_paths = video_paths[:max_videos]

    if cache_path and Path(cache_path).exists():
        data = read_json(Path(cache_path))
        videos = data["videos"] if isinstance(data, dict) and "videos" in data else data
        selected_ids = {path.stem for path in video_paths}
        return [item for item in videos if item["video_id"] in selected_ids], video_paths

    detector = PoseDetector(model_path, image_size=int(calibration["track_config"]["imgsz"]))
    videos = []
    for index, video_path in enumerate(video_paths, 1):
        print(f"[{index}/{len(video_paths)}] tracking {video_path.name}", flush=True)
        videos.append(_track_video(video_path, detector, calibration["track_config"]))

    if cache_path:
        write_json(Path(cache_path), {"config": calibration["track_config"], "videos": videos})
    return videos, video_paths


def color_for(index):
    rng = np.random.default_rng(index + 17)
    return tuple(int(v) for v in rng.integers(60, 245, size=3))


def selected_track_count(video_tracks, calibration):
    return len(_selected_tracks(video_tracks, calibration))


def observations_by_frame(video_tracks):
    by_frame = {}
    for track_id, track in enumerate(video_tracks["tracks"]):
        color = color_for(track_id)
        for obs in track["obs"]:
            by_frame.setdefault(int(obs["frame"]), []).append((track_id, color, obs))
    return by_frame


def read_frame(cap, frame_idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    return frame if ok else None


def draw_observations(frame, observations):
    for track_id, color, obs in observations:
        box = [int(round(v)) for v in obs["box"]]
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
        points = np.asarray(obs["k"], dtype=np.int32)
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 3, color, -1)
        label = f"T{track_id}"
        cv2.putText(
            frame,
            label,
            (box[0], max(16, box[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame


def make_tile(frame, text, thumb_width):
    h, w = frame.shape[:2]
    thumb_height = max(1, int(round(thumb_width * h / max(w, 1))))
    resized = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
    header = np.full((34, thumb_width, 3), 245, dtype=np.uint8)
    cv2.putText(header, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([header, resized])


def make_contact_sheet(video_path, video_tracks, summary_text, out_path, frames, thumb_width):
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or video_tracks.get("frame_count", 0) or 1)
    sample_frames = np.linspace(0, max(frame_count - 1, 0), num=max(frames, 1), dtype=int)
    by_frame = observations_by_frame(video_tracks)
    tracked_frames = sorted(by_frame)

    tiles = []
    for sample in sample_frames:
        frame = read_frame(cap, int(sample))
        if frame is None:
            continue
        nearest = None
        if tracked_frames:
            nearest = min(tracked_frames, key=lambda item: abs(item - int(sample)))
            if abs(nearest - int(sample)) > 10:
                nearest = None
        if nearest is not None:
            frame = draw_observations(frame, by_frame.get(nearest, []))
            det_count = len(by_frame.get(nearest, []))
            label = f"f{int(sample)} near {nearest} det {det_count}"
        else:
            label = f"f{int(sample)} det 0"
        tiles.append(make_tile(frame, label, thumb_width))
    cap.release()

    if not tiles:
        return

    columns = 4
    rows = []
    tile_h, tile_w = tiles[0].shape[:2]
    blank = np.full_like(tiles[0], 255)
    for start in range(0, len(tiles), columns):
        row_tiles = tiles[start : start + columns]
        while len(row_tiles) < columns:
            row_tiles.append(blank)
        rows.append(np.hstack(row_tiles))
    body = np.vstack(rows)
    header = np.full((54, body.shape[1], 3), 250, dtype=np.uint8)
    cv2.putText(header, summary_text, (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([header, body]))


def write_html_index(rows, output_dir):
    lines = [
        "<!doctype html>",
        "<meta charset='utf-8'>",
        "<title>Count Review</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px} img{max-width:100%;border:1px solid #ddd} .item{margin:28px 0}</style>",
        "<h1>Count Review</h1>",
    ]
    for row in rows:
        title = (
            f"{row['video_id']} | auto={row['auto_count']} "
            f"selected={row['selected_tracks']} raw={row['raw_tracks']}"
        )
        if row.get("gt_count") is not None:
            title += f" gt={row['gt_count']} err={row['count_error']}"
        lines.append("<div class='item'>")
        lines.append(f"<h2>{title}</h2>")
        lines.append(f"<img src='{Path(row['review_image']).name}' alt='{row['video_id']}'>")
        lines.append("</div>")
    (output_dir / "index.html").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration = read_json(Path(args.calibration))
    labels = load_labels(args.label_json)
    cache_path = Path(args.tracks_cache) if args.tracks_cache else output_dir / "tracks_cache.json"
    tracks, video_paths = load_or_build_tracks(
        args.input_dir,
        cache_path,
        calibration,
        Path(args.model),
        args.max_videos,
    )
    track_by_id = {item["video_id"]: item for item in tracks}

    rows = []
    overrides = {}
    for video_path in video_paths:
        video_id = video_path.stem
        if video_id not in track_by_id:
            continue
        video_tracks = track_by_id[video_id]
        auto_count = _predicted_count(video_tracks, calibration)
        raw_tracks = len(video_tracks["tracks"])
        selected_tracks = selected_track_count(video_tracks, calibration)
        gt_count = labels.get(video_id)
        row = {
            "video_id": video_id,
            "auto_count": int(auto_count),
            "selected_tracks": int(selected_tracks),
            "raw_tracks": int(raw_tracks),
            "frame_count": int(video_tracks.get("frame_count", 0)),
            "gt_count": int(gt_count) if gt_count is not None else None,
            "count_error": int(abs(auto_count - gt_count)) if gt_count is not None else None,
            "review_image": str(output_dir / f"{video_id}.jpg"),
        }
        rows.append(row)
        overrides[video_id] = int(auto_count)

        gt_text = f" gt={gt_count}" if gt_count is not None else ""
        summary = (
            f"{video_id} auto={auto_count} selected={selected_tracks} "
            f"raw={raw_tracks}{gt_text}"
        )
        make_contact_sheet(
            video_path,
            video_tracks,
            summary,
            output_dir / f"{video_id}.jpg",
            args.frames,
            args.thumb_width,
        )

    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video_id",
                "auto_count",
                "selected_tracks",
                "raw_tracks",
                "frame_count",
                "gt_count",
                "count_error",
                "review_image",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / "count_overrides_template.json", overrides)
    write_json(output_dir / "summary.json", {"videos": rows})
    write_html_index(rows, output_dir)
    print(f"wrote {output_dir / 'index.html'}")
    print(f"wrote {output_dir / 'count_overrides_template.json'}")


if __name__ == "__main__":
    main()

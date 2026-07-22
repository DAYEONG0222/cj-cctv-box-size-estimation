import json
import itertools
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


# 컨베이어 레일의 실제 폭(cm). 대회 제공 정보라 저장소에 두지 않고
# calibration.json 의 "rail_width_cm" 에서 run_inference() 가 읽어 설정한다.
RAIL_WIDTH_CM = None


def _soft_sigmoid(x):
    # Exported YOLO pose models already emit confidence-like values.
    return x


def _letterbox(image, size=640, color=(114, 114, 114)):
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    pad_width = size - new_width
    pad_height = size - new_height
    left = pad_width // 2
    top = pad_height // 2
    output = cv2.copyMakeBorder(
        resized,
        top,
        pad_height - top,
        left,
        pad_width - left,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return output, ratio, left, top


def _nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        current_box = boxes[current]
        rest = boxes[order[1:]]
        xx1 = np.maximum(current_box[0], rest[:, 0])
        yy1 = np.maximum(current_box[1], rest[:, 1])
        xx2 = np.minimum(current_box[2], rest[:, 2])
        yy2 = np.minimum(current_box[3], rest[:, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_current = max(0.0, (current_box[2] - current_box[0]) * (current_box[3] - current_box[1]))
        area_rest = np.maximum(0.0, rest[:, 2] - rest[:, 0]) * np.maximum(0.0, rest[:, 3] - rest[:, 1])
        iou = inter / (area_current + area_rest - inter + 1e-9)
        order = order[1:][iou < iou_threshold]
    return keep


def _quad_area(points):
    points = np.asarray(points, dtype=np.float32)
    v1 = points[1] - points[0]
    v2 = points[2] - points[0]
    v3 = points[3] - points[1]
    v4 = points[2] - points[1]
    a = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
    b = abs(float(v3[0] * v4[1] - v3[1] * v4[0]))
    return float(a + b)


def _euclidean(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def _top_face_axes(points):
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return None
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    edges = np.roll(ordered, -1, axis=0) - ordered
    lengths = np.linalg.norm(edges, axis=1)
    if float(np.min(lengths)) < 1e-3:
        return None

    axis0 = edges[0] - edges[2]
    axis1 = edges[1] - edges[3]
    len0 = float((lengths[0] + lengths[2]) / 2.0)
    len1 = float((lengths[1] + lengths[3]) / 2.0)

    norm0 = float(np.linalg.norm(axis0))
    norm1 = float(np.linalg.norm(axis1))
    if norm0 < 1e-6 or norm1 < 1e-6:
        return None
    return {
        "len0": len0,
        "len1": len1,
        "vec0": axis0 / norm0,
        "vec1": axis1 / norm1,
    }


def _semantic_measurements(points, box, item):
    axes = _top_face_axes(points)
    if axes is None:
        side_01 = _euclidean(points[1], points[0])
        side_23 = _euclidean(points[3], points[2])
        side_02 = _euclidean(points[2], points[0])
        side_13 = _euclidean(points[3], points[1])
        len0 = (side_01 + side_23) / 2.0
        len1 = (side_02 + side_13) / 2.0
        vec0 = np.asarray([1.0, 0.0], dtype=np.float32)
        vec1 = np.asarray([0.0, 1.0], dtype=np.float32)
    else:
        len0 = axes["len0"]
        len1 = axes["len1"]
        vec0 = axes["vec0"]
        vec1 = axes["vec1"]

    rail_dir = np.asarray(
        [float(item.get("rail_dir_x", 0.0)), float(item.get("rail_dir_y", 0.0))],
        dtype=np.float32,
    )
    rail_norm = float(np.linalg.norm(rail_dir))
    if rail_norm < 1e-6:
        rail_dir = np.asarray([0.0, 1.0], dtype=np.float32)
    else:
        rail_dir = rail_dir / rail_norm

    score0 = abs(float(np.dot(vec0, rail_dir)))
    score1 = abs(float(np.dot(vec1, rail_dir)))
    if score0 >= score1:
        top_d = len0
        top_w = len1
        alignment = score0
    else:
        top_d = len1
        top_w = len0
        alignment = score1

    box = np.asarray(box, dtype=np.float32)
    box_h = float(max(box[3] - box[1], 0.0))
    top_bottom_y = float(np.max(np.asarray(points, dtype=np.float32)[:, 1]))
    height_px = float(max(0.0, min(box_h, float(box[3]) - top_bottom_y)))
    return float(top_w), float(top_d), height_px, float(alignment)


class PoseDetector:
    def __init__(self, model_path, image_size=640):
        self.image_size = image_size
        available = set(ort.get_available_providers())
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, frame, conf_threshold=0.12, iou_threshold=0.5):
        image, ratio, pad_x, pad_y = _letterbox(frame, self.image_size)
        blob = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.session.run(None, {self.input_name: blob})[0]
        pred = np.squeeze(raw).T

        scores = _soft_sigmoid(pred[:, 4])
        mask = scores > conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = pred[mask, :4].astype(np.float32)
        scores = scores[mask].astype(np.float32)
        keypoints = pred[mask, 5:].reshape(-1, 4, 3).astype(np.float32)

        boxes = np.empty_like(boxes_xywh)
        boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        keep = _nms(boxes, scores, iou_threshold)
        detections = []
        height, width = frame.shape[:2]
        for idx in keep:
            box = boxes[idx].copy()
            kpts = keypoints[idx].copy()
            box[[0, 2]] = (box[[0, 2]] - pad_x) / ratio
            box[[1, 3]] = (box[[1, 3]] - pad_y) / ratio
            kpts[:, 0] = (kpts[:, 0] - pad_x) / ratio
            kpts[:, 1] = (kpts[:, 1] - pad_y) / ratio
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            kpts[:, 0] = np.clip(kpts[:, 0], 0, width)
            kpts[:, 1] = np.clip(kpts[:, 1], 0, height)
            detections.append(_make_detection(box, float(scores[idx]), kpts))
        return detections


def _make_detection(box, conf, keypoints):
    points = keypoints[:, :2].astype(np.float32)
    kconf = keypoints[:, 2].astype(np.float32)
    side_01 = _euclidean(points[1], points[0])
    side_23 = _euclidean(points[3], points[2])
    side_02 = _euclidean(points[2], points[0])
    side_13 = _euclidean(points[3], points[1])
    return {
        "box": [float(x) for x in box],
        "conf": float(conf),
        "k": [[float(x), float(y)] for x, y in points],
        "kc": [float(x) for x in kconf],
        "center": [float(x) for x in points.mean(axis=0)],
        "area": _quad_area(points),
        "s01": float(side_01),
        "s23": float(side_23),
        "s02": float(side_02),
        "s13": float(side_13),
    }


def _fit_rail_model(frame, detections):
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(equalized, (3, 3), 0)
    edges = cv2.Canny(blurred, 35, 120)
    mask = np.zeros_like(edges)
    mask[int(height * 0.02) : height, int(width * 0.12) : int(width * 0.88)] = 255
    edges = cv2.bitwise_and(edges, mask)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=38,
        minLineLength=55,
        maxLineGap=28,
    )
    if lines is None:
        return None

    y_ref = height * 0.65
    candidates = []
    for raw_line in lines[:, 0, :]:
        x1, y1, x2, y2 = [float(v) for v in raw_line]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 55 or abs(dy) < 30:
            continue
        slope = dx / dy
        if not (-1.2 < slope < 1.2):
            continue
        intercept = x1 - slope * y1
        x_ref = slope * y_ref + intercept
        if not (-0.05 * width < x_ref < 1.05 * width):
            continue
        y_low, y_high = sorted([y1, y2])
        candidates.append(
            {
                "m": slope,
                "b": intercept,
                "len": length,
                "yr": (y_low, y_high),
            }
        )
    if len(candidates) < 2:
        return None

    det_refs = []
    for det in detections:
        if det["conf"] < 0.18:
            continue
        box = det["box"]
        center_x, center_y = det["center"]
        box_width = box[2] - box[0]
        side_ref = max(det["s01"], det["s23"], det["s02"], det["s13"], box_width, 20.0)
        det_refs.append((center_x, center_y, side_ref))

    pairs = []
    for i, left in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            right = candidates[j]
            slope_diff = abs(left["m"] - right["m"])
            if slope_diff > 0.35:
                continue
            left_x_ref = left["m"] * y_ref + left["b"]
            right_x_ref = right["m"] * y_ref + right["b"]
            sep_ref = abs(left_x_ref - right_x_ref)
            if sep_ref < 25 or sep_ref > 480:
                continue
            overlap = max(
                0.0,
                min(left["yr"][1], right["yr"][1]) - max(left["yr"][0], right["yr"][0]),
            )
            if overlap < 35:
                continue

            inside = 0
            ratios = []
            for center_x, center_y, side_ref in det_refs:
                lx = left["m"] * center_y + left["b"]
                rx = right["m"] * center_y + right["b"]
                rail_left, rail_right = sorted([lx, rx])
                rail_width = rail_right - rail_left
                if rail_width <= 15 or rail_width > 550:
                    continue
                margin = max(20.0, rail_width * 0.25)
                if rail_left - margin <= center_x <= rail_right + margin:
                    inside += 1
                    ratios.append(rail_width / max(side_ref, 1.0))

            if det_refs:
                if inside == 0:
                    continue
                inside_frac = inside / len(det_refs)
                ratio_penalty = float(np.mean([abs(math.log(max(r, 0.05) / 1.45)) for r in ratios]))
            else:
                inside_frac = 0.0
                ratio_penalty = 0.5

            # If there are plausible box-guided pairs, avoid choosing container walls.
            if ratio_penalty > 0.9:
                continue

            center_ref = (left_x_ref + right_x_ref) / 2.0
            central_penalty = abs(center_ref - width * 0.5) / width
            score = (
                120.0 * inside_frac
                + 0.08 * (left["len"] + right["len"])
                + 0.08 * overlap
                - 45.0 * ratio_penalty
                - 55.0 * central_penalty
                - 60.0 * slope_diff
            )
            pairs.append((score, left, right))

    if not pairs:
        return None

    _, left, right = max(pairs, key=lambda item: item[0])
    if left["m"] * y_ref + left["b"] > right["m"] * y_ref + right["b"]:
        left, right = right, left
    return {"left": (left["m"], left["b"]), "right": (right["m"], right["b"])}


def _line_x_of_y(point_a, point_b):
    x1, y1 = [float(v) for v in point_a]
    x2, y2 = [float(v) for v in point_b]
    dy = y2 - y1
    if abs(dy) < 8.0:
        return None
    m = (x2 - x1) / dy
    b = x1 - m * y1
    return (m, b)


def _rail_model_from_keypoints(points, frame_shape):
    height, width = frame_shape[:2]
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return None
    if float(np.ptp(pts[:, 1])) < max(25.0, height * 0.06):
        return None

    # The rail model predicts four rail-corner keypoints. Avoid depending on
    # annotation order: split into far/near pairs and connect left-to-left,
    # right-to-right to form x = m*y + b rail boundary lines.
    by_y = pts[np.argsort(pts[:, 1])]
    far_pair = by_y[:2][np.argsort(by_y[:2, 0])]
    near_pair = by_y[2:][np.argsort(by_y[2:, 0])]

    left = _line_x_of_y(far_pair[0], near_pair[0])
    right = _line_x_of_y(far_pair[1], near_pair[1])
    if left is None or right is None:
        return None

    y_ref = height * 0.65
    if left[0] * y_ref + left[1] > right[0] * y_ref + right[1]:
        left, right = right, left

    widths = []
    for y in (height * 0.35, height * 0.65, height * 0.9):
        rail_width = (right[0] * y + right[1]) - (left[0] * y + left[1])
        if not (15.0 <= rail_width <= max(550.0, width * 0.95)):
            return None
        widths.append(float(rail_width))
    if max(widths) / max(min(widths), 1.0) > 8.0:
        return None
    return {"left": left, "right": right, "source": "rail_pose"}


def _rail_width_center(model, y):
    left_m, left_b = model["left"]
    right_m, right_b = model["right"]
    left_x = left_m * y + left_b
    right_x = right_m * y + right_b
    return abs(right_x - left_x), (left_x + right_x) / 2.0


def _rail_model_supported_by_boxes(model, detections, frame_shape, config):
    if not detections:
        return True
    rail_cfg = config.get("rail_detector", {})
    height, width = frame_shape[:2]
    min_inside_frac = float(rail_cfg.get("min_box_inside_frac", 0.25))
    max_ratio_penalty = float(rail_cfg.get("max_box_ratio_penalty", 1.2))
    inside = 0
    penalties = []
    for det in detections:
        if float(det.get("conf", 0.0)) < float(rail_cfg.get("box_support_min_conf", 0.16)):
            continue
        center_x, center_y = [float(v) for v in det["center"]]
        if not (0.0 <= center_y <= height):
            continue
        rail_width, rail_center = _rail_width_center(model, center_y)
        if not (15.0 <= rail_width <= max(550.0, width * 0.95)):
            continue
        half_width = rail_width / 2.0
        margin = max(20.0, rail_width * float(rail_cfg.get("box_inside_margin_frac", 0.35)))
        if abs(center_x - rail_center) <= half_width + margin:
            inside += 1
            box = det["box"]
            side_ref = max(
                float(det.get("s01", 0.0)),
                float(det.get("s23", 0.0)),
                float(det.get("s02", 0.0)),
                float(det.get("s13", 0.0)),
                float(box[2] - box[0]),
                20.0,
            )
            penalties.append(abs(math.log(max(rail_width / side_ref, 0.05) / 1.45)))

    usable = sum(1 for det in detections if float(det.get("conf", 0.0)) >= float(rail_cfg.get("box_support_min_conf", 0.16)))
    if usable == 0:
        return True
    inside_frac = inside / usable
    if inside_frac < min_inside_frac:
        return False
    if penalties and float(np.mean(penalties)) > max_ratio_penalty:
        return False
    return True


def _rail_models_consistent(candidate, current, frame_shape, config):
    if current is None:
        return True
    rail_cfg = config.get("rail_detector", {})
    height, width = frame_shape[:2]
    max_width_delta = float(rail_cfg.get("max_update_width_delta", 0.45))
    max_center_delta = float(rail_cfg.get("max_update_center_delta", 0.22))
    max_slope_delta = float(rail_cfg.get("max_update_slope_delta", 0.35))
    for y in (height * 0.35, height * 0.65, height * 0.9):
        cand_width, cand_center = _rail_width_center(candidate, y)
        curr_width, curr_center = _rail_width_center(current, y)
        if curr_width <= 1.0:
            continue
        if abs(cand_width - curr_width) / curr_width > max_width_delta:
            return False
        if abs(cand_center - curr_center) / max(width, 1.0) > max_center_delta:
            return False

    cand_slope = (candidate["left"][0] + candidate["right"][0]) / 2.0
    curr_slope = (current["left"][0] + current["right"][0]) / 2.0
    if abs(cand_slope - curr_slope) > max_slope_delta:
        return False
    return True


def _fit_rail_model_from_detector(frame, rail_detector, config, detections=None):
    if rail_detector is None:
        return None
    rail_cfg = config.get("rail_detector", {})
    box_detections = detections or []
    rail_detections = rail_detector.detect(
        frame,
        conf_threshold=float(rail_cfg.get("conf", 0.2)),
        iou_threshold=float(rail_cfg.get("iou", 0.5)),
    )
    best = None
    for det in rail_detections:
        kmean = float(np.mean(det["kc"]))
        if kmean < float(rail_cfg.get("min_kmean", 0.15)):
            continue
        model = _rail_model_from_keypoints(det["k"], frame.shape)
        if model is None:
            continue
        if not _rail_model_supported_by_boxes(model, box_detections, frame.shape, config):
            continue
        score = float(det["conf"]) * max(kmean, 0.01) * math.sqrt(max(float(det["area"]), 1.0))
        if best is None or score > best[0]:
            best = (score, model)
    return best[1] if best is not None else None


def _attach_rail_features(detections, rail_model):
    for det in detections:
        det["rail_width_px"] = 0.0
        det["cm_per_px"] = 0.0
        det["rail_dir_x"] = 0.0
        det["rail_dir_y"] = 0.0
        det["rail_norm_x"] = 0.0
        det["rail_norm_y"] = 0.0
        if not rail_model:
            continue
        center_y = float(det["center"][1])
        left_m, left_b = rail_model["left"]
        right_m, right_b = rail_model["right"]
        rail_width = abs((right_m * center_y + right_b) - (left_m * center_y + left_b))
        if 15.0 <= rail_width <= 550.0:
            det["rail_width_px"] = float(rail_width)
            det["cm_per_px"] = float(RAIL_WIDTH_CM / rail_width)
            rail_dir = np.asarray([(left_m + right_m) / 2.0, 1.0], dtype=np.float32)
            rail_dir = rail_dir / max(float(np.linalg.norm(rail_dir)), 1e-6)
            rail_norm = np.asarray([rail_dir[1], -rail_dir[0]], dtype=np.float32)
            det["rail_dir_x"] = float(rail_dir[0])
            det["rail_dir_y"] = float(rail_dir[1])
            det["rail_norm_x"] = float(rail_norm[0])
            det["rail_norm_y"] = float(rail_norm[1])


def _track_match_score(track, detection):
    distance = _euclidean(track["center"], detection["center"])
    track_area = max(float(track["area"]), 1.0)
    size_ratio = abs(math.log(max(float(detection["area"]), 1.0) / track_area))
    return distance + 25.0 * size_ratio


def _append_track_detection(track, frame_idx, detection):
    track["last"] = frame_idx
    track["center"] = detection["center"]
    track["area"] = detection["area"]
    track["obs"].append({"frame": frame_idx, **detection})


def _associate_tracks(tracks, detections, frame_idx, max_gap, threshold, candidate_track_indices=None):
    if candidate_track_indices is None:
        candidate_track_indices = range(len(tracks))
    assigned_detections = set()
    matched_tracks = set()
    for track_idx in candidate_track_indices:
        track = tracks[track_idx]
        if frame_idx - track["last"] > max_gap:
            continue
        best_idx = None
        best_score = float("inf")
        for det_idx, det in enumerate(detections):
            if det_idx in assigned_detections:
                continue
            score = _track_match_score(track, det)
            if score < best_score:
                best_score = score
                best_idx = det_idx
        if best_idx is not None and best_score < threshold:
            _append_track_detection(track, frame_idx, detections[best_idx])
            assigned_detections.add(best_idx)
            matched_tracks.add(track_idx)
    return matched_tracks, assigned_detections


def _track_video(video_path, detector, config, rail_detector=None):
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    step = int(config["step"])
    rail_update_frames = int(config.get("rail_update_frames", 30))
    rail_model = None
    last_rail_update = -10**9
    tracks = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step:
            frame_idx += 1
            continue

        byte_track = bool(config.get("byte_track", False))
        detect_conf = float(config.get("low_conf", config["conf"])) if byte_track else float(config["conf"])
        raw_detections = detector.detect(frame, detect_conf, config["iou"])
        detections = []
        for det in raw_detections:
            box = det["box"]
            box_w = box[2] - box[0]
            box_h = box[3] - box[1]
            if box_w < config["raw_min_box_w"] or box_h < config["raw_min_box_h"]:
                continue
            if det["area"] < config["raw_min_area"]:
                continue
            if float(np.mean(det["kc"])) < config["raw_min_kmean"]:
                continue
            detections.append(det)

        if rail_model is None or frame_idx - last_rail_update >= rail_update_frames:
            updated_rail_model = _fit_rail_model_from_detector(frame, rail_detector, config, detections=detections)
            rail_cfg = config.get("rail_detector", {})
            if updated_rail_model is None and detections and rail_cfg.get("fallback_hough", True):
                updated_rail_model = _fit_rail_model(frame, detections)
            if updated_rail_model is not None and not _rail_models_consistent(
                updated_rail_model, rail_model, frame.shape, config
            ):
                updated_rail_model = None
            if updated_rail_model is not None:
                rail_model = updated_rail_model
                last_rail_update = frame_idx
        _attach_rail_features(detections, rail_model)

        max_gap = step * int(config["max_gap_steps"])
        if byte_track:
            high_conf = float(config.get("high_conf", config["conf"]))
            low_match = float(config.get("low_track_match", config["track_match"]))
            high_detections = [det for det in detections if float(det["conf"]) >= high_conf]
            low_detections = [det for det in detections if float(det["conf"]) < high_conf]

            matched_high, assigned_high = _associate_tracks(
                tracks, high_detections, frame_idx, max_gap, float(config["track_match"])
            )
            active_unmatched = [
                idx
                for idx, track in enumerate(tracks)
                if idx not in matched_high and frame_idx - track["last"] <= max_gap
            ]
            matched_low, _ = _associate_tracks(
                tracks, low_detections, frame_idx, max_gap, low_match, active_unmatched
            )

            for det_idx, det in enumerate(high_detections):
                if det_idx in assigned_high:
                    continue
                tracks.append(
                    {
                        "first": frame_idx,
                        "last": frame_idx,
                        "center": det["center"],
                        "area": det["area"],
                        "obs": [{"frame": frame_idx, **det}],
                    }
                )
        else:
            _, assigned = _associate_tracks(tracks, detections, frame_idx, max_gap, float(config["track_match"]))
            for det_idx, det in enumerate(detections):
                if det_idx in assigned:
                    continue
                tracks.append(
                    {
                        "first": frame_idx,
                        "last": frame_idx,
                        "center": det["center"],
                        "area": det["area"],
                        "obs": [{"frame": frame_idx, **det}],
                    }
                )
            frame_idx += 1
            continue

        frame_idx += 1

    cap.release()
    return {
        "video_id": Path(video_path).stem,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "tracks": [{"first": t["first"], "last": t["last"], "obs": t["obs"]} for t in tracks],
    }


def _track_stats(track):
    obs = track["obs"]
    conf = np.asarray([o["conf"] for o in obs], dtype=np.float32)
    area = np.asarray([o["area"] for o in obs], dtype=np.float32)
    kmean = np.asarray([np.mean(o["kc"]) for o in obs], dtype=np.float32)
    quality = conf * np.sqrt(np.maximum(area, 1.0)) * kmean
    best = obs[int(np.argmax(quality))]
    box = np.asarray(best["box"], dtype=np.float32)
    points = np.asarray(best["k"], dtype=np.float32)
    top_w, top_d, height_px, top_align = _semantic_measurements(points, box, best)
    side_a, side_b = sorted([top_w, top_d])
    box_w = float(box[2] - box[0])
    box_h = float(box[3] - box[1])

    scaled_rows = []
    for item in obs:
        scale = float(item.get("cm_per_px", 0.0))
        if scale <= 0.0:
            continue
        item_box = item["box"]
        item_top_w, item_top_d, item_height_px, item_align = _semantic_measurements(
            np.asarray(item["k"], dtype=np.float32),
            np.asarray(item_box, dtype=np.float32),
            item,
        )
        scaled_rows.append(
            [
                item_top_w * scale,
                item_top_d * scale,
                item_height_px * scale,
                (item_box[2] - item_box[0]) * scale,
                (item_box[3] - item_box[1]) * scale,
                math.sqrt(max(item["area"], 0.0)) * scale,
                float(item.get("rail_width_px", 0.0)),
                item_align,
            ]
        )

    if scaled_rows:
        scaled = np.asarray(scaled_rows, dtype=np.float32)
        med_scaled = np.median(scaled[:, :6], axis=0)
        mean_scaled = np.mean(scaled[:, :6], axis=0)
        p25_scaled = np.percentile(scaled[:, :6], 25, axis=0)
        p75_scaled = np.percentile(scaled[:, :6], 75, axis=0)
        std_scaled = np.std(scaled[:, :6], axis=0)
        sorted_sides = np.sort(scaled[:, :2], axis=1)
        legacy_scaled = np.column_stack([sorted_sides[:, 0], sorted_sides[:, 1], scaled[:, 3], scaled[:, 4], scaled[:, 5]])
        med_legacy = np.median(legacy_scaled, axis=0)
        mean_legacy = np.mean(legacy_scaled, axis=0)
        p25_legacy = np.percentile(legacy_scaled, 25, axis=0)
        p75_legacy = np.percentile(legacy_scaled, 75, axis=0)
        std_legacy = np.std(legacy_scaled, axis=0)
        rail_width = float(np.median(scaled[:, 6]))
        cm_per_px = float(RAIL_WIDTH_CM / rail_width) if rail_width > 0.0 else 0.0
        scaled_count = int(len(scaled_rows))
        mean_top_align = float(np.mean(scaled[:, 7]))
    else:
        med_scaled = np.zeros(6, dtype=np.float32)
        mean_scaled = np.zeros(6, dtype=np.float32)
        p25_scaled = np.zeros(6, dtype=np.float32)
        p75_scaled = np.zeros(6, dtype=np.float32)
        std_scaled = np.zeros(6, dtype=np.float32)
        med_legacy = np.zeros(5, dtype=np.float32)
        mean_legacy = np.zeros(5, dtype=np.float32)
        p25_legacy = np.zeros(5, dtype=np.float32)
        p75_legacy = np.zeros(5, dtype=np.float32)
        std_legacy = np.zeros(5, dtype=np.float32)
        rail_width = 0.0
        cm_per_px = 0.0
        scaled_count = 0
        mean_top_align = 0.0

    best_scale = float(best.get("cm_per_px", 0.0))
    if best_scale > 0.0:
        best_side_a, best_side_b = sorted([top_w, top_d])
        best_scaled = [
            top_w * best_scale,
            top_d * best_scale,
            height_px * best_scale,
            box_w * best_scale,
            box_h * best_scale,
            math.sqrt(max(best["area"], 0.0)) * best_scale,
        ]
        best_legacy = [
            best_side_a * best_scale,
            best_side_b * best_scale,
            box_w * best_scale,
            box_h * best_scale,
            math.sqrt(max(best["area"], 0.0)) * best_scale,
        ]
    else:
        best_scaled = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        best_legacy = [0.0, 0.0, 0.0, 0.0, 0.0]

    first_center = np.asarray(obs[0]["center"], dtype=np.float32)
    last_center = np.asarray(obs[-1]["center"], dtype=np.float32)
    travel_px = float(np.linalg.norm(last_center - first_center))
    travel_cm = travel_px * cm_per_px if cm_per_px > 0.0 else 0.0
    return {
        "n": len(obs),
        "duration": track["last"] - track["first"] + 1,
        "mean_conf": float(conf.mean()),
        "max_conf": float(conf.max()),
        "mean_k": float(kmean.mean()),
        "mean_area": float(area.mean()),
        "max_area": float(area.max()),
        "best_frame": int(best["frame"]),
        "side_a": float(side_a),
        "side_b": float(side_b),
        "top_w": float(top_w),
        "top_d": float(top_d),
        "height_px": float(height_px),
        "top_align": float(top_align),
        "mean_top_align": mean_top_align,
        "boxw": box_w,
        "boxh": box_h,
        "cx": float(points[:, 0].mean()),
        "cy": float(points[:, 1].mean()),
        "area": float(best["area"]),
        "ratio": float(side_b / max(side_a, 1e-6)),
        "proxy_vol": float(best["area"] * max(box_h, 1.0)),
        "rail_width_px": rail_width,
        "cm_per_px": cm_per_px,
        "scaled_count": scaled_count,
        "best_top_w_cm": float(best_scaled[0]),
        "best_top_d_cm": float(best_scaled[1]),
        "best_height_cm": float(best_scaled[2]),
        "best_boxw_cm": float(best_scaled[3]),
        "best_boxh_cm": float(best_scaled[4]),
        "best_sqrt_area_cm": float(best_scaled[5]),
        "best_side_a_cm": float(best_legacy[0]),
        "best_side_b_cm": float(best_legacy[1]),
        "median_top_w_cm": float(med_scaled[0]),
        "median_top_d_cm": float(med_scaled[1]),
        "median_height_cm": float(med_scaled[2]),
        "median_boxw_cm": float(med_scaled[3]),
        "median_boxh_cm": float(med_scaled[4]),
        "median_sqrt_area_cm": float(med_scaled[5]),
        "median_side_a_cm": float(med_legacy[0]),
        "median_side_b_cm": float(med_legacy[1]),
        "mean_top_w_cm": float(mean_scaled[0]),
        "mean_top_d_cm": float(mean_scaled[1]),
        "mean_height_cm": float(mean_scaled[2]),
        "mean_boxw_cm": float(mean_scaled[3]),
        "mean_boxh_cm": float(mean_scaled[4]),
        "mean_sqrt_area_cm": float(mean_scaled[5]),
        "mean_side_a_cm": float(mean_legacy[0]),
        "mean_side_b_cm": float(mean_legacy[1]),
        "p25_top_w_cm": float(p25_scaled[0]),
        "p25_top_d_cm": float(p25_scaled[1]),
        "p25_height_cm": float(p25_scaled[2]),
        "p25_boxw_cm": float(p25_scaled[3]),
        "p25_boxh_cm": float(p25_scaled[4]),
        "p25_sqrt_area_cm": float(p25_scaled[5]),
        "p25_side_a_cm": float(p25_legacy[0]),
        "p25_side_b_cm": float(p25_legacy[1]),
        "p75_top_w_cm": float(p75_scaled[0]),
        "p75_top_d_cm": float(p75_scaled[1]),
        "p75_height_cm": float(p75_scaled[2]),
        "p75_boxw_cm": float(p75_scaled[3]),
        "p75_boxh_cm": float(p75_scaled[4]),
        "p75_sqrt_area_cm": float(p75_scaled[5]),
        "p75_side_a_cm": float(p75_legacy[0]),
        "p75_side_b_cm": float(p75_legacy[1]),
        "std_top_w_cm": float(std_scaled[0]),
        "std_top_d_cm": float(std_scaled[1]),
        "std_height_cm": float(std_scaled[2]),
        "std_boxw_cm": float(std_scaled[3]),
        "std_boxh_cm": float(std_scaled[4]),
        "std_sqrt_area_cm": float(std_scaled[5]),
        "std_side_a_cm": float(std_legacy[0]),
        "std_side_b_cm": float(std_legacy[1]),
        "travel_px": travel_px,
        "travel_cm": travel_cm,
        "travel_cm_per_frame": travel_cm / max(float(track["last"] - track["first"] + 1), 1.0),
    }


def _selected_tracks(video_tracks, calibration):
    cfg = calibration["select_config"]
    selected = []
    for track in video_tracks["tracks"]:
        stats = _track_stats(track)
        if stats["n"] < cfg["min_obs"]:
            continue
        if stats["mean_conf"] < cfg["mean_conf"] or stats["mean_k"] < cfg["mean_k"]:
            continue
        selected.append(stats)
    return selected


def _size_features(track, meta):
    width = max(float(meta["width"]), 1.0)
    height = max(float(meta["height"]), 1.0)
    frames = max(float(meta["frame_count"]), 1.0)
    values = [
        track["side_a"] / width,
        track["side_b"] / width,
        track["boxw"] / width,
        track["boxh"] / height,
        math.sqrt(max(track["area"], 0.0)) / width,
        track["cx"] / width,
        track["cy"] / height,
        track["best_frame"] / frames,
        track["n"] / max(frames / 5.0, 1.0),
        track["duration"] / frames,
        track["ratio"],
        track["mean_conf"],
        track["mean_k"],
        track["side_a"] / max(track["boxw"], 1.0),
        track["side_b"] / max(track["boxh"], 1.0),
        track["boxh"] / max(track["boxw"], 1.0),
        track["max_area"] / max(track["mean_area"], 1.0),
        track["rail_width_px"] / width,
        track["cm_per_px"],
        track["scaled_count"] / max(track["n"], 1.0),
        track["best_side_a_cm"] / RAIL_WIDTH_CM,
        track["best_side_b_cm"] / RAIL_WIDTH_CM,
        track["best_boxw_cm"] / RAIL_WIDTH_CM,
        track["best_boxh_cm"] / RAIL_WIDTH_CM,
        track["best_sqrt_area_cm"] / RAIL_WIDTH_CM,
        track["median_side_a_cm"] / RAIL_WIDTH_CM,
        track["median_side_b_cm"] / RAIL_WIDTH_CM,
        track["median_boxw_cm"] / RAIL_WIDTH_CM,
        track["median_boxh_cm"] / RAIL_WIDTH_CM,
        track["median_sqrt_area_cm"] / RAIL_WIDTH_CM,
        track["mean_side_a_cm"] / RAIL_WIDTH_CM,
        track["mean_side_b_cm"] / RAIL_WIDTH_CM,
        track["mean_boxw_cm"] / RAIL_WIDTH_CM,
        track["mean_boxh_cm"] / RAIL_WIDTH_CM,
        track["mean_sqrt_area_cm"] / RAIL_WIDTH_CM,
        track["p25_side_a_cm"] / RAIL_WIDTH_CM,
        track["p25_side_b_cm"] / RAIL_WIDTH_CM,
        track["p25_boxw_cm"] / RAIL_WIDTH_CM,
        track["p25_boxh_cm"] / RAIL_WIDTH_CM,
        track["p25_sqrt_area_cm"] / RAIL_WIDTH_CM,
        track["p75_side_a_cm"] / RAIL_WIDTH_CM,
        track["p75_side_b_cm"] / RAIL_WIDTH_CM,
        track["p75_boxw_cm"] / RAIL_WIDTH_CM,
        track["p75_boxh_cm"] / RAIL_WIDTH_CM,
        track["p75_sqrt_area_cm"] / RAIL_WIDTH_CM,
        track["std_side_a_cm"] / RAIL_WIDTH_CM,
        track["std_side_b_cm"] / RAIL_WIDTH_CM,
        track["std_boxw_cm"] / RAIL_WIDTH_CM,
        track["std_boxh_cm"] / RAIL_WIDTH_CM,
        track["std_sqrt_area_cm"] / RAIL_WIDTH_CM,
        track["travel_px"] / width,
        track["travel_cm"] / RAIL_WIDTH_CM,
        track["travel_cm_per_frame"],
    ]
    values.extend(v * v for v in values[:8])
    return np.asarray(values, dtype=np.float64)


def _raw_track_features(track):
    obs = track["obs"]
    return {
        "n": len(obs),
        "mc": float(np.mean([o["conf"] for o in obs])),
        "mk": float(np.mean([np.mean(o["kc"]) for o in obs])),
        "ma": float(max(o["area"] for o in obs)),
        "dur": track["last"] - track["first"] + 1,
    }


def _count_features(video_tracks):
    raw = [_raw_track_features(t) for t in video_tracks["tracks"]]
    frames = max(float(video_tracks["frame_count"]), 1.0)
    values = [frames / 30.0, float(len(raw))]
    for min_obs in [1, 2, 3, 4, 5, 7, 10]:
        for min_conf in [0.12, 0.16, 0.2, 0.28, 0.36]:
            values.append(
                float(sum(1 for item in raw if item["n"] >= min_obs and item["mc"] >= min_conf and item["mk"] >= 0.55))
            )
    for min_obs in [1, 2, 3, 5]:
        values.append(float(sum(1 for item in raw if item["n"] >= min_obs and item["mk"] >= 0.35)))
    if raw:
        values.extend(
            [
                float(np.mean([item["n"] for item in raw])),
                float(np.max([item["n"] for item in raw])),
                float(np.mean([item["mc"] for item in raw])),
                float(np.mean([item["mk"] for item in raw])),
                float(np.sum([item["dur"] for item in raw]) / frames),
                float(np.sum([math.sqrt(item["ma"]) for item in raw]) / 100.0),
            ]
        )
    else:
        values.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return np.asarray(values, dtype=np.float64)


def _linear_predict(features, model):
    x = (features - np.asarray(model["scaler_mean"], dtype=np.float64)) / np.asarray(model["scaler_scale"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    return float(np.dot(coef, x) + float(model["intercept"]))


def _poly_transform(features, model):
    x = (features - np.asarray(model["scaler_mean"], dtype=np.float64)) / np.asarray(model["scaler_scale"], dtype=np.float64)
    powers = model["poly_powers"]
    transformed = []
    for power_row in powers:
        value = 1.0
        for idx, power in enumerate(power_row):
            if power:
                value *= x[idx] ** power
        transformed.append(value)
    return np.asarray(transformed, dtype=np.float64)


def _predict_size(track, meta, calibration):
    model = calibration["size_model"]
    features = _size_features(track, meta)
    coef = np.asarray(model["coef"], dtype=np.float64)
    intercept = np.asarray(model["intercept"], dtype=np.float64)
    if "poly_powers" in model:
        transformed = _poly_transform(features, model)
    else:
        transformed = (features - np.asarray(model["scaler_mean"], dtype=np.float64)) / np.asarray(
            model["scaler_scale"], dtype=np.float64
        )
    pred = coef.dot(transformed) + intercept
    model_type = str(model.get("type", ""))
    if "semantic" in model_type or "physical_axes" in model_type:
        return np.clip(pred, 4.0, 80.0)
    return np.clip(np.sort(pred), 4.0, 80.0)


def _volume(dims):
    dims = np.asarray(dims, dtype=np.float64)
    return float(dims[0] * dims[1] * dims[2])


def _physical_axis_estimate(track):
    w = float(track.get("median_top_w_cm", 0.0) or track.get("best_top_w_cm", 0.0))
    d = float(track.get("median_top_d_cm", 0.0) or track.get("best_top_d_cm", 0.0))
    h = float(track.get("median_height_cm", 0.0) or track.get("best_height_cm", 0.0))
    if h <= 1.0:
        h = float(track.get("median_boxh_cm", 0.0) or track.get("best_boxh_cm", 0.0))
    estimate = np.asarray([w, d, h], dtype=np.float64)
    if not np.all(np.isfinite(estimate)) or float(np.max(estimate)) <= 1.0:
        return None
    return np.maximum(estimate, 1.0)


def _height_smallest_preserve_wd(candidate):
    candidate = np.asarray(candidate, dtype=np.float64)
    smallest = float(np.min(candidate))
    if abs(float(candidate[2]) - smallest) < 1e-6:
        return candidate
    corrected = candidate.copy()
    replace_idx = 0 if abs(float(corrected[0]) - smallest) <= abs(float(corrected[1]) - smallest) else 1
    corrected[replace_idx] = corrected[2]
    corrected[2] = smallest
    return corrected


def _maybe_correct_height_axis(candidate, track, config):
    if not bool(config.get("conditional_height_correction", False)):
        return candidate

    candidate = np.asarray(candidate, dtype=np.float64)
    smallest = float(np.min(candidate))
    current_h = float(candidate[2])
    if abs(current_h - smallest) < 1e-6:
        return candidate

    align = float(track.get("mean_top_align", track.get("top_align", 0.0)))
    if align < float(config.get("min_height_correction_align", 0.95)):
        return candidate

    if int(track.get("scaled_count", 0)) < int(config.get("min_height_correction_scaled_count", 4)):
        return candidate

    if current_h / max(smallest, 1.0) < float(config.get("min_height_correction_ratio", 2.1)):
        return candidate

    height_estimate = float(track.get("median_boxh_cm", 0.0) or track.get("best_boxh_cm", 0.0))
    if height_estimate <= 1.0:
        return candidate

    margin = float(config.get("height_correction_margin_cm", 5.0))
    if abs(smallest - height_estimate) + margin >= abs(current_h - height_estimate):
        return candidate

    return _height_smallest_preserve_wd(candidate)


def _assign_dims_to_physical_axes(dims, track, config):
    dims = np.asarray(dims, dtype=np.float64)
    if bool(config.get("height_is_smallest", False)):
        sorted_dims = np.sort(dims)
        fallback = np.asarray([sorted_dims[2], sorted_dims[1], sorted_dims[0]], dtype=np.float64)

        top_w = float(track.get("median_top_w_cm", 0.0) or track.get("best_top_w_cm", 0.0))
        top_d = float(track.get("median_top_d_cm", 0.0) or track.get("best_top_d_cm", 0.0))
        estimate = np.asarray([top_w, top_d], dtype=np.float64)
        if not np.all(np.isfinite(estimate)) or float(np.max(estimate)) <= 1.0:
            return fallback

        min_align = float(config.get("min_top_axis_align", 0.55))
        if float(track.get("mean_top_align", track.get("top_align", 0.0))) < min_align:
            return fallback

        candidates = [
            np.asarray([sorted_dims[2], sorted_dims[1], sorted_dims[0]], dtype=np.float64),
            np.asarray([sorted_dims[1], sorted_dims[2], sorted_dims[0]], dtype=np.float64),
        ]
        best = min(candidates, key=lambda item: float(np.mean(np.abs(item[:2] - estimate))))
        score = float(np.mean(np.abs(best[:2] - estimate)))
        max_mae = float(config.get("max_axis_match_mae", 18.0))
        max_rel = float(config.get("max_axis_match_relative", 0.55))
        rel_score = score / max(float(np.mean(sorted_dims[1:])), 1.0)
        if score > max_mae and rel_score > max_rel:
            return fallback
        return best

    estimate = _physical_axis_estimate(track)
    if estimate is None:
        return dims
    min_align = float(config.get("min_top_axis_align", 0.55))
    if float(track.get("mean_top_align", track.get("top_align", 0.0))) < min_align:
        return dims

    best = None
    for perm in itertools.permutations(range(3)):
        candidate = dims[list(perm)]
        score = float(np.mean(np.abs(candidate - estimate)))
        if best is None or score < best[0]:
            best = (score, candidate)
    max_mae = float(config.get("max_axis_match_mae", 18.0))
    max_rel = float(config.get("max_axis_match_relative", 0.55))
    rel_score = best[0] / max(float(np.mean(dims)), 1.0)
    if best[0] > max_mae and rel_score > max_rel:
        return dims
    return _maybe_correct_height_axis(best[1], track, config)


def _template(calibration, count):
    dims = [np.asarray(d, dtype=np.float64) for d in calibration["template_dims"]]
    if not dims or count <= 0:
        return []
    window = int(calibration["template_window"])
    output = []
    for index in range(count):
        quantile = (index + 0.5) / max(count, 1)
        center = min(len(dims) - 1, max(0, int(quantile * len(dims))))
        left = max(0, center - window)
        right = min(len(dims), center + window + 1)
        output.append(np.mean(dims[left:right], axis=0))
    return output


def _dominant_motion_axis(video_tracks):
    directions = []
    weights = []
    for track in video_tracks["tracks"]:
        obs = track["obs"]
        if len(obs) < 2:
            continue
        start = np.asarray(obs[0]["center"], dtype=np.float64)
        end = np.asarray(obs[-1]["center"], dtype=np.float64)
        delta = end - start
        norm = float(np.linalg.norm(delta))
        if norm < 5.0:
            continue
        directions.append(delta / norm)
        weights.append(float(len(obs)))
    if not directions:
        return np.asarray([0.0, 1.0], dtype=np.float64)

    reference = directions[int(np.argmax(weights))]
    aligned = [item if float(np.dot(item, reference)) >= 0.0 else -item for item in directions]
    axis = np.average(np.vstack(aligned), axis=0, weights=np.asarray(weights, dtype=np.float64))
    norm = float(np.linalg.norm(axis))
    if norm < 1e-6:
        return reference
    return axis / norm


def _event_crossing_count(video_tracks, config):
    axis = _dominant_motion_axis(video_tracks)
    rows = []
    values = []
    for track in video_tracks["tracks"]:
        obs = track["obs"]
        centers = np.asarray([item["center"] for item in obs], dtype=np.float64)
        projected = centers.dot(axis)
        values.extend(projected.tolist())
        conf = float(np.mean([item["conf"] for item in obs]))
        kmean = float(np.mean([np.mean(item["kc"]) for item in obs]))
        rows.append(
            {
                "n": len(obs),
                "min": float(projected.min()),
                "max": float(projected.max()),
                "span": float(projected.max() - projected.min()),
                "conf": conf,
                "kmean": kmean,
            }
        )
    if not values:
        return 0

    line = float(np.percentile(np.asarray(values, dtype=np.float64), float(config["line_percentile"])))
    count = 0
    for row in rows:
        if row["n"] < int(config["min_obs"]):
            continue
        if row["conf"] < float(config["min_conf"]):
            continue
        if row["kmean"] < float(config["min_kmean"]):
            continue
        if row["span"] < float(config["min_span"]):
            continue
        if row["min"] <= line <= row["max"]:
            count += 1
    return count


def _predicted_count(video_tracks, calibration):
    video_id = str(video_tracks.get("video_id", ""))
    overrides = calibration.get("count_overrides", {})
    if video_id in overrides:
        return max(1, min(40, int(overrides[video_id])))
    count = int(round(_linear_predict(_count_features(video_tracks), calibration["count_model"])))
    count = max(1, min(40, count))

    event_config = calibration.get("event_count_config", {})
    if event_config.get("enabled", False):
        event_count = _event_crossing_count(video_tracks, event_config)
        max_delta = int(event_config.get("max_blend_delta", 2))
        if event_count > 0 and abs(event_count - count) <= max_delta:
            count = int(round((count + event_count) / 2.0))
            count = max(1, min(40, count))
    return count


def _predict_video_objects(video_tracks, calibration):
    model_type = str(calibration.get("size_model", {}).get("type", ""))
    semantic_size = "semantic" in model_type or "physical_axes" in model_type
    axis_config = calibration.get("axis_assignment", {})
    assign_axes = bool(axis_config.get("enabled", False))
    selected = _selected_tracks(video_tracks, calibration)
    selected.sort(key=lambda item: item["proxy_vol"], reverse=True)

    count = _predicted_count(video_tracks, calibration)

    size_predictions = []
    for track in selected:
        size_predictions.append((_predict_size(track, video_tracks, calibration), track))
    size_predictions.sort(key=lambda item: _volume(item[0]), reverse=True)
    size_predictions = size_predictions[:count]

    template = _template(calibration, count)
    alpha = float(calibration["blend_alpha"])
    blended = []
    for index in range(count):
        if index < len(size_predictions):
            pred_dims, pred_track = size_predictions[index]
            dims = alpha * pred_dims + (1.0 - alpha) * template[index]
        else:
            pred_track = None
            dims = template[index]
        if semantic_size:
            dims = np.clip(dims, 4.0, 80.0)
        else:
            dims = np.clip(np.sort(dims), 4.0, 80.0)
        if assign_axes and not semantic_size:
            if pred_track is not None:
                dims = _assign_dims_to_physical_axes(dims, pred_track, axis_config)
            elif bool(axis_config.get("height_is_smallest", False)):
                sorted_dims = np.sort(dims)
                dims = np.asarray([sorted_dims[2], sorted_dims[1], sorted_dims[0]], dtype=np.float64)
        blended.append(np.asarray(dims, dtype=np.float64))

    blended.sort(key=_volume, reverse=True)
    objects = []
    for idx, dims in enumerate(blended):
        if assign_axes and not semantic_size:
            out_w, out_d, out_h = dims
        else:
            out_w = dims[0] if semantic_size else dims[2]
            out_d = dims[1]
            out_h = dims[2] if semantic_size else dims[0]
        objects.append(
            {
                "box_id": idx,
                "size_cm": {
                    "w": round(float(out_w), 3),
                    "d": round(float(out_d), 3),
                    "h": round(float(out_h), 3),
                },
            }
        )
    return objects


def run_inference(input_dir, output_path, model_path, calibration_path):
    input_dir = Path(input_dir)
    with open(calibration_path, "r", encoding="utf-8") as f:
        calibration = json.load(f)

    global RAIL_WIDTH_CM
    RAIL_WIDTH_CM = float(calibration["rail_width_cm"])
    track_config = calibration["track_config"]
    detector = PoseDetector(model_path, image_size=int(track_config["imgsz"]))
    rail_detector = None
    rail_cfg = track_config.get("rail_detector", {})
    if rail_cfg.get("enabled", False):
        rail_model_path = model_path.parent / str(rail_cfg.get("model_name", "rail_model.onnx"))
        if rail_model_path.exists():
            rail_detector = PoseDetector(rail_model_path, image_size=int(rail_cfg.get("imgsz", track_config["imgsz"])))
    videos = []
    for video_path in sorted(input_dir.glob("*.mp4")):
        tracks = _track_video(video_path, detector, track_config, rail_detector=rail_detector)
        videos.append(
            {
                "video_id": video_path.stem,
                "objects": _predict_video_objects(tracks, calibration),
            }
        )

    output = {"videos": videos}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

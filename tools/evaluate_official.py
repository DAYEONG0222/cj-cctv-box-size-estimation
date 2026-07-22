"""evaluate_official.py — 대회 공식 채점 방식 재현 (PDF p.6 "채점 방식" 그대로)

기존 tools/evaluate_pipeline.py 와의 차이 (2026-07-13 발견):
  ① pair 오차 = 세 변 |오차| "합산" (÷3 하지 않음)         ← 기존은 err/(total*3)
  ② 길이 불일치 시 "짧은 쪽의 앞부분"을 (0,0,0) padding    ← 기존은 뒤(end)에 padding
  체적 내림차순 정렬이므로 front-pad 는 zero 가 "가장 큰" 박스와 매칭된다.
  → 카운트 오차 비용이 기존 채점기 대비 3~12배. 빈예측 1영상 ≈ 64~75 (리더보드 실측과 일치).

공식 절차 (PDF):
  Step1. 정답을 체적(w*d*h) 내림차순 정렬
  Step2. 예측을 체적 내림차순 정렬
  Step3. pairwise. 길이가 다르면 짧은 쪽 "앞부분"을 (0,0,0) 으로 padding
  Step4. pair 마다 세 변 오차(축은 MAE 최소 permutation 으로 자동매핑)를 "모두 합산",
         전체 pair 평균 = 영상 MAE
  Score = Mean(video MAE)   — 낮을수록 우수

사용:
  python tools/evaluate_official.py --labels assignment1/dataset/train_label.json --pred <predictions.json>
  python tools/evaluate_official.py --selftest
predictions.json 형식: result.json 과 동일 ({"videos":[{"video_id","objects":[{"size_cm":{w,d,h}}]}]})
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

_PERMS = list(itertools.permutations(range(3)))


def _dims(obj):
    size = obj["size_cm"]
    return np.asarray([size["w"], size["d"], size["h"]], dtype=np.float64)


def _volume(dims):
    return float(np.prod(dims))


def official_video_error(gt_objects, pred_objects):
    """PDF Step1~4. front-pad + 3변 합산 + pair 평균."""
    gt = sorted([_dims(o) for o in gt_objects], key=_volume, reverse=True)
    pred = sorted([_dims(o) for o in pred_objects], key=_volume, reverse=True)
    total = max(len(gt), len(pred))
    if total == 0:
        return 0.0
    zero = np.zeros(3, dtype=np.float64)
    gt = [zero] * (total - len(gt)) + gt        # Step3: 짧은 쪽 "앞부분" padding
    pred = [zero] * (total - len(pred)) + pred
    err = 0.0
    for g, p in zip(gt, pred):
        err += min(float(np.abs(g - p[list(perm)]).sum()) for perm in _PERMS)
    return err / total                           # Step4: 3변 합의 pair 평균 (÷3 없음)


def _load_labels(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {item["video_id"]: item["objects"] for item in data["videos"]}


def summarize(labels, predictions):
    rows = []
    for video in predictions["videos"]:
        video_id = video["video_id"]
        gt_objects = labels[video_id]
        pred_objects = video["objects"]
        mae = official_video_error(gt_objects, pred_objects)
        rows.append(
            {
                "video_id": video_id,
                "mae": round(mae, 4),
                "pred_count": len(pred_objects),
                "gt_count": len(gt_objects),
                "count_error": len(pred_objects) - len(gt_objects),
            }
        )
    maes = [r["mae"] for r in rows]
    n_countmiss = sum(1 for r in rows if r["count_error"] != 0)
    return {
        "videos": len(rows),
        "Score(video_mean_mae)": round(float(np.mean(maes)), 4) if maes else 0.0,
        "video_median_mae": round(float(np.median(maes)), 4) if maes else 0.0,
        "video_p90_mae": round(float(np.percentile(maes, 90)), 4) if maes else 0.0,
        "count_exact": len(rows) - n_countmiss,
        "count_miss_videos": n_countmiss,
        "count_abs_sum": int(sum(abs(r["count_error"]) for r in rows)),
        "worst_10": sorted(rows, key=lambda r: r["mae"], reverse=True)[:10],
        "rows": rows,
    }


def _selftest():
    ok = True

    def check(name, got, want, tol=1e-6):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  [{'OK' if good else 'FAIL'}] {name}: got {got:.4f}  want {want:.4f}")

    B = lambda w, d, h: {"size_cm": {"w": w, "d": d, "h": h}}
    # 1. 완전 일치 → 0
    gt = [B(50, 45, 25), B(30, 28, 15), B(18, 15, 9)]
    check("exact match", official_video_error(gt, gt), 0.0)
    # 2. 축 permutation 무관 → 0
    rot = [B(45, 25, 50), B(15, 30, 28), B(9, 18, 15)]
    check("axis rotation", official_video_error(gt, rot), 0.0)
    # 3. 빈 예측 = GT 3변합의 평균 (front/end 무관)
    want = np.mean([sum(o["size_cm"].values()) for o in gt])
    check("empty pred", official_video_error(gt, []), float(want))
    # 4. front-pad: gt 2개 / pred 1개(작은쪽만 맞춤) → zero 가 '큰' gt(50,45,25)와 매칭
    gt2 = [B(50, 45, 25), B(18, 15, 9)]
    pr1 = [B(18, 15, 9)]
    check("front-pad big-vs-zero", official_video_error(gt2, pr1), (50 + 45 + 25) / 2.0)
    # 5. 대칭: pred 가 많아도 동일 로직 (gt 1개 / pred 2개)
    check("over-count symmetric", official_video_error(pr1, gt2), (50 + 45 + 25) / 2.0)
    # 6. ÷3 없음: 한 쌍 오차 (w+1, d+2, h+3) → 6.0 (기존 채점기면 2.0)
    check("no /3", official_video_error([B(30, 20, 10)], [B(31, 22, 13)]), 6.0)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="GT label json (train_label.json)")
    ap.add_argument("--pred", help="predictions json (result.json 형식)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--per-video", action="store_true", help="영상별 전체 출력")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if _selftest() else 1)
    if not (a.labels and a.pred):
        raise SystemExit("--labels 와 --pred 필요 (또는 --selftest)")
    labels = _load_labels(a.labels)
    predictions = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    s = summarize(labels, predictions)
    rows = s.pop("rows")
    print(json.dumps(s, ensure_ascii=False, indent=2))
    if a.per_video:
        print("\nvideo_id        mae     pred/gt")
        for r in sorted(rows, key=lambda r: r["mae"], reverse=True):
            mark = "" if r["count_error"] == 0 else f"  ← count {r['count_error']:+d}"
            print(f"{r['video_id']}  {r['mae']:8.3f}  {r['pred_count']}/{r['gt_count']}{mark}")


if __name__ == "__main__":
    main()

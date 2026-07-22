# CCTV 화물 크기 추정 · CCTV Cargo Box Size Estimation

> 단안 컨베이어 CCTV 영상만으로 지나가는 박스의 실제 3D 크기(가로·세로·높이, cm)를 추정하는 컴퓨터비전 파이프라인

**2026 CJ대한통운 미래기술챌린지 · 과제1** · 팀 `문앞에놔주세요` · 🏆 중간평가 **7위** → 최종평가 **9위**

`Python` · `YOLO11-pose` · `ONNX Runtime` · `OpenCV` · `Ridge Regression` · `Docker`

---

## 개요

깊이 센서나 별도 계측 장비 없이, **단안 컨베이어 CCTV 영상 하나**만으로 박스의 실제 치수를 cm 단위로 추정합니다. 데이터 라벨링 → 모델 학습(YOLO11-pose) → ONNX 변환 → 추론·캘리브레이션·후처리 보정까지 갖춘 **엔드투엔드 컴퓨터비전 파이프라인**입니다.

추론 코드는 Ultralytics 없이 **ONNX Runtime · OpenCV · NumPy만으로** 동작하도록 구성해, 대회의 고정 Docker 환경(A100 GPU, 표준 ONNX 오퍼레이터만 허용)에서 그대로 실행됩니다.

## 성과

| 평가 | 순위 | 평균 오차 |
| --- | --- | --- |
| 중간평가 | **7위** | 13.269 cm |
| 최종평가 | **9위** | 24.573 cm |

> 정답 대비 오차(cm)가 낮을수록 상위. 평가 서버: NVIDIA A100 40GB, 고정 Docker 환경.

## 문제 정의

- **입력**: 컨베이어 위를 지나가는 박스들이 담긴 `.mp4` 영상
- **출력**: 영상별 각 박스의 `size_cm: { w, d, h }` (`result.json`)
- **어려움**: 단안 영상에는 절대 스케일 정보가 없습니다. 원근·촬영 각도·조명에 따라 픽셀 크기가 달라지고, 같은 박스도 프레임마다 다르게 보입니다.

## 파이프라인

```mermaid
flowchart LR
    video["입력 영상 (.mp4)"] --> detect["YOLO11-pose 검출<br/>(5프레임마다)"]
    detect --> box["박스 윗면 4점"]
    detect --> rail["컨베이어 레일 4점"]
    rail --> calib["픽셀 → cm 스케일 추정<br/>(실제 레일 폭 기준)"]
    box --> track["시간축 greedy 트래킹"]
    calib --> track
    track --> reg["크기 회귀 (Ridge/다항)<br/>+ count 보정 + 템플릿"]
    reg --> axis["물리 축 할당 (w·d·h)"]
    axis --> out["result.json"]
```

## 핵심 구현

1. **이중 YOLO11s-pose 검출** — 박스 **윗면 4개 키포인트** 검출 모델과 **컨베이어 레일 4개 키포인트** 검출 모델을 각각 학습(imgsz 1280, 100 epoch). 학습 후 ONNX로 export하고, 런타임에서는 ONNX Runtime만 사용합니다.
2. **레일 기반 캘리브레이션** — 알려진 **실제 레일 폭**을 기준으로 프레임별 픽셀→cm 스케일을 추정합니다. 레일 키포인트가 불안정한 프레임은 라인 피팅으로 폴백합니다.
3. **시간축 트래킹** — 5프레임마다 검출한 윗면 사각형을 greedy 매칭해 박스별 트랙을 만들고, 트랙 통계(중앙값 등)로 단일 프레임의 노이즈를 흡수합니다.
4. **크기 회귀 + 보정** — 트랙 feature로 Ridge/다항 회귀를 예측하고, train 스플릿에서 학습한 **count 보정 ridge 모델**과 **부피-랭크 템플릿**을 블렌딩해 안정성을 높였습니다.
5. **물리 축 할당** — 예측한 세 변을 레일 법선 방향(w)·레일 진행 방향(d)·높이(h)에 매핑합니다. 무작정 큰순/작은순으로 강제하지 않고, 윗면 기하와 정렬도로 판단하며 조건부 높이 보정을 포함합니다.

## 기술 스택

| 구분 | 기술 |
| --- | --- |
| 검출 모델 | Ultralytics YOLO11s-pose, PyTorch (학습 시) |
| 추론 | ONNX Runtime (GPU), OpenCV, NumPy |
| 후처리 | scikit-learn (Ridge), SciPy |
| 배포 | ONNX (opset 17), Docker |
| 평가 환경 | Ubuntu 22.04, Python 3.11, CUDA 12.1, A100 40GB |

## 프로젝트 구조

```text
src/
  solver.py          # 추론 파이프라인 (검출·캘리브·트래킹·회귀·축 할당)
  calibration.json   # 회귀 계수·부피 템플릿 (제공 데이터로 학습 — 저장소 미포함)
checkpoints/         # box_pose / rail 모델 (.onnx)
train_src/           # 학습 코드·설정 (README, requirements 포함)
tools/               # 캘리브레이션 재학습·교차검증·공식 평가 스크립트
```

> 대용량 모델 가중치(`.pt`/`.onnx`)와 학습 산출물은 원본 보존을 위해 로컬에만 두고 Git에서는 제외합니다.

## 실행 방법

```bash
# 대회 고정 Docker 환경 기준
python main.py --input_dir /data/test_videos
# → result.json 생성
```

`main.py`는 `checkpoints/`의 ONNX 모델과 `src/calibration.json`을 로드해, 입력 디렉터리의 모든 `.mp4`를 처리하고 영상별 박스 크기를 `result.json`으로 출력합니다.

## 팀 프로젝트

2026 CJ대한통운 미래기술챌린지 과제1을 팀 **문앞에놔주세요**로 참가해 함께 개발했습니다.
## 데이터 안내

대회에서 제공한 학습 데이터·라벨(`train_label.json`)과 평가 환경 파일(Docker 이미지 구성)은 공개가 허용되지 않아 저장소에 포함하지 않았습니다. 학습된 ONNX 모델과 `src/calibration.json`(제공 데이터로 학습한 회귀 계수·보정 템플릿)도 같은 이유로 제외했습니다. 참가자가 직접 작성한 학습·추론 코드는 전부 포함되어 있습니다.

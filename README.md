# CCTV 화물 크기 추정 · CCTV Cargo Box Size Estimation

> 단안 컨베이어 CCTV 영상만으로 지나가는 박스의 실제 3D 크기(가로·세로·높이, cm)를 추정하는 컴퓨터비전 파이프라인

**2026 CJ대한통운 미래기술챌린지 · 과제1** · 팀 `문앞에놔주세요` · 중간평가 **7위** → 최종평가 **9위**

`Python` · `YOLO11-pose` · `ONNX Runtime` · `OpenCV` · `Ridge Regression` · `Docker`

---

## 이 저장소에 담긴 코드

| 구분 | 내용 | 저장소 포함 |
| --- | --- | --- |
| `src/solver.py` (2026-07-03) | 레일 폭 기반 스케일 + 트래킹 + Ridge 회귀·템플릿 블렌딩 파이프라인. **최종 제출 이전 버전** | 포함 |
| 최종 제출본 `main.py` (2026-07-16) | 레일 기준 조감도(BEV) 변환 + 롤러 간격 기반 세로 스케일 + 트래킹 후처리 + 크기 보정·높이 회귀 | 미포함 |
| `tools/` | 캘리브레이션 재학습·교차검증·공식 채점 재현 스크립트 | 포함 |
| `train_src/` | 학습 설정과 ONNX 변환 코드 | 포함 |

최종 제출본은 대회 제공 학습 데이터에서 맞춘 보정 계수와 통계값이 코드 안에 들어 있어 저장소에 넣지 않았습니다. 아래 **성과의 순위·오차는 최종 제출본 기준**이며, 이 저장소의 `solver.py`로 낸 점수가 아닙니다.

## 역할

3인 팀 프로젝트입니다.

| 담당 | 작업 |
| --- | --- |
| 김다영 | 레일 기반 캘리브레이션(실제 레일 폭 기준 픽셀→cm 변환), 레일 키포인트가 불안정한 프레임의 라인 피팅 폴백, Ultralytics 없이 동작하는 ONNX Runtime 추론 코드(letterbox 전처리·NMS·키포인트 디코딩), 캘리브레이션 계수의 JSON 분리 |
| 팀원 | YOLO11-pose 모델 2종 학습, 공식 채점 재현기(`tools/evaluate_official.py`) |
| 팀 공동 | 데이터 라벨링, 최종 제출본 `main.py` 작성 |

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
- **배포 제약**: 평가 환경은 고정 Docker라 패키지를 추가로 설치할 수 없고, 표준 ONNX 오퍼레이터만 허용됩니다.

## 파이프라인 (`src/solver.py`)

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

1. **이중 YOLO11s-pose 검출** — 박스 **윗면 4개 키포인트** 모델과 **컨베이어 레일 4개 키포인트** 모델을 ONNX로 변환해 사용합니다.
2. **레일 기반 캘리브레이션** — 대회에서 알려 준 실제 레일 폭을 기준으로 프레임별 픽셀→cm 스케일을 추정합니다. 레일 키포인트가 불안정한 프레임은 라인 피팅으로 보완합니다.
3. **시간축 트래킹** — 5프레임마다 검출한 윗면 사각형을 greedy 매칭해 박스별 트랙을 만들고, 트랙 통계(중앙값 등)로 단일 프레임의 노이즈를 줄입니다.
4. **크기 회귀 + 보정** — 트랙 특징으로 Ridge/다항 회귀를 예측하고, 박스 개수 보정 모델과 부피 순위 템플릿을 섞습니다.
5. **물리 축 할당** — 예측한 세 변을 레일 법선 방향(w)·레일 진행 방향(d)·높이(h)에 매핑합니다. 크기순으로 강제하지 않고 윗면 기하와 정렬도로 판단합니다.

## ONNX 추론을 직접 구현한 이유

평가 환경에 Ultralytics를 설치할 수 없어서, 프레임워크가 내부에서 처리하던 단계를 ONNX Runtime·OpenCV·NumPy로 직접 구현했습니다.

- **letterbox**: 비율을 유지한 채 입력 크기에 맞추고 남는 영역을 채운 뒤, 검출 좌표를 원본 좌표로 되돌립니다.
- **NMS**: 겹치는 검출 중 점수가 높은 것만 남깁니다.
- **키포인트 디코딩**: 출력 텐서에서 박스·신뢰도·키포인트 채널을 나눠 원본 좌표로 변환합니다.

## 기술 스택

| 구분 | 기술 |
| --- | --- |
| 검출 모델 | Ultralytics YOLO11s-pose, PyTorch (학습 시) |
| 추론 | ONNX Runtime, OpenCV, NumPy |
| 후처리 | scikit-learn (Ridge), SciPy |
| 배포 | ONNX (opset 17), Docker |
| 평가 환경 | Ubuntu 22.04, Python 3.11, CUDA 12.1, A100 40GB |

## 프로젝트 구조

```text
src/
  solver.py          # 추론 파이프라인 (검출·캘리브레이션·트래킹·회귀·축 할당)
  calibration.json   # 회귀 계수·부피 템플릿 (제공 데이터로 학습 — 저장소 미포함)
checkpoints/         # box / rail 키포인트 모델 (.onnx — 저장소 미포함)
train_src/           # 학습 설정·ONNX 변환 코드
tools/               # 캘리브레이션 재학습·교차검증·공식 채점 재현 스크립트
```

## 실행 방법

ONNX 모델과 `calibration.json`이 저장소에 없으므로 그대로는 실행되지 않습니다. 두 파일을 갖춘 환경에서는 아래처럼 실행합니다.

```python
from pathlib import Path
from src.solver import run_inference

run_inference(
    input_dir="videos/",
    output_path="result.json",
    model_path=Path("checkpoints/model.onnx"),
    calibration_path="src/calibration.json",
)
```

## 데이터 안내

대회 규정상 공개할 수 없는 자료는 저장소에 넣지 않았습니다.

- 대회 제공 학습 데이터·라벨, Hidden Test Set, 정답 데이터, 평가 환경 파일
- 제공 데이터로 학습한 ONNX 모델과 `src/calibration.json`(회귀 계수·보정 템플릿, 레일 실측 폭)
- 제공 데이터에서 맞춘 계수가 들어 있는 최종 제출본 `main.py`

참가자가 작성한 학습·추론 코드 중 위 항목에 해당하지 않는 것만 포함했습니다.

# Training Notes

The primary detector used by this submission is a YOLO11s-pose model trained
for one class, `box`, with four top-face keypoints. The local training run is
preserved in `train-15/` in the project workspace. Its key settings were:

- task: pose
- base model: `yolo11s-pose.pt`
- image size: 1280
- epochs: 100
- batch: 4

The submitted ONNX model was exported from:

```text
train-15/weights/best.pt
```

A second YOLO11s-pose model trained in `train-16/` detects the conveyor rail
quadrilateral with four keypoints. It is exported as
`checkpoints/rail_model.onnx` and is used to convert pixel measurements to
centimeters from the known rail width (provided by the competition; not stored in this repository).

with:

```python
from ultralytics import YOLO

model = YOLO("train-15/weights/best.pt")
model.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False, nms=False)
```

The final size estimator combines:

- ONNX pose detections sampled every 5 frames.
- Greedy temporal tracking over keypoint quadrilaterals.
- Rail-keypoint boundary estimation, with line-fitting fallback, to estimate a
  local scale from the known conveyor width.
- A count correction ridge model trained from the provided train split.
- A rail-aware dimension calibration ridge model blended with train-set
  volume-rank templates.
- A final axis assignment step that maps the predicted side-length set to
  rail-normal `w`, rail-direction `d`, and height-proxy `h` without forcing
  largest/middle/smallest output order.

The runtime inference code does not import Ultralytics; it uses only
ONNX Runtime, OpenCV, NumPy, and the JSON calibration file.

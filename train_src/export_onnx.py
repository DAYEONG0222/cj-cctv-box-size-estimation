from pathlib import Path

from ultralytics import YOLO


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "train-15" / "weights" / "best.pt"
    model = YOLO(str(source))
    model.export(
        format="onnx",
        imgsz=640,
        opset=17,
        simplify=False,
        dynamic=False,
        nms=False,
    )


if __name__ == "__main__":
    main()

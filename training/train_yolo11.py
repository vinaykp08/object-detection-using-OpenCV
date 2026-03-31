import os
import sys

from ultralytics import YOLO

# Make project root importable (if needed for paths)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


def main():
    """
    Train YOLO11 on the small COCO8 dataset for demo.
    Ultralytics will auto-download coco8 dataset.
    """
    model = YOLO("yolo11n.pt")  # auto-download if not present
    model.train(
        data="coco8.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        project="runs/train",
        name="yolo11_coco8",
    )


if __name__ == "__main__":
    main()

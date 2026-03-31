import argparse
import os
import sys

import cv2

# Make project root importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from inference.detector import YoloV11Detector
from utils.paths import PROJECT_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv11 image detection")
    parser.add_argument(
        "--source", type=str, required=True, help="Path to input image"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "images"),
        help="Directory to save output image",
    )
    parser.add_argument(
        "--show", action="store_true", help="Show image with detections"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    img = cv2.imread(args.source)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.source}")

    detector = YoloV11Detector()
    img_out, detections = detector.predict_and_draw(img)

    basename = os.path.basename(args.source)
    save_path = os.path.join(args.save_dir, f"det_{basename}")
    cv2.imwrite(save_path, img_out)

    print(f"Saved output to: {save_path}")
    print("Detections:")
    for det in detections:
        print(det)

    if args.show:
        cv2.imshow("YOLOv11 Image Detection", img_out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

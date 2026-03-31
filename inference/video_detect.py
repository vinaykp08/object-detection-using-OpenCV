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
    parser = argparse.ArgumentParser(description="YOLOv11 video detection")
    parser.add_argument(
        "--source", type=str, required=True, help="Path to input video"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "videos"),
        help="Directory to save output video",
    )
    parser.add_argument(
        "--show", action="store_true", help="Show video with detections"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    basename = os.path.basename(args.source)
    out_path = os.path.join(args.save_dir, f"det_{basename}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    detector = YoloV11Detector()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_out, _ = detector.predict_and_draw(frame)
        writer.write(frame_out)

        if args.show:
            cv2.imshow("YOLOv11 Video Detection", frame_out)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved output video to: {out_path}")


if __name__ == "__main__":
    main()

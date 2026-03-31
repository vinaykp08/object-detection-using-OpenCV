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
    parser = argparse.ArgumentParser(description="YOLOv11 webcam detection")
    parser.add_argument(
        "--camera-id", type=int, default=0, help="Webcam device index"
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save webcam session to video file",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "webcam"),
        help="Directory to save output video if --save-video is set",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam with id {args.camera_id}")

    writer = None
    if args.save_video:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(args.save_dir, "webcam_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        print(f"Saving webcam video to: {out_path}")

    detector = YoloV11Detector()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_out, _ = detector.predict_and_draw(frame)

        if writer is not None:
            writer.write(frame_out)

        cv2.imshow("YOLOv11 Webcam Detection", frame_out)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

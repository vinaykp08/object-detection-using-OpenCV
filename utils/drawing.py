import cv2
from typing import List, Dict, Tuple

def draw_detections(
    image,
    detections: List[Dict],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    font_scale: float = 0.5,
):
    """
    detections: list of dicts with
        {
          "bbox": [x1, y1, x2, y2],
          "conf": float,
          "class_id": int,
          "label": str
        }
    """
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        conf = det["conf"]
        label = det["label"]

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(image, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(
            image,
            text,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return image

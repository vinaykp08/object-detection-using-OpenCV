import os
import sys
from typing import List, Dict

import cv2
import numpy as np
from ultralytics import YOLO

# Make project root importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from utils.paths import DEFAULT_WEIGHTS_PATH
from utils.drawing import draw_detections


class YoloV11Detector:
    def __init__(
        self,
        weights_path: str | None = None,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        device: str | None = None,
    ):
        """
        weights_path: path to YOLO11 .pt weights
        """
        if weights_path is None:
            weights_path = str(DEFAULT_WEIGHTS_PATH)

        self.model = YOLO(weights_path)  # auto-download if not present
        self.conf = conf_thresh
        self.iou = iou_thresh
        self.device = device
        self.names = self.model.names  # COCO classes dict

    def predict(
        self, image_bgr: np.ndarray
    ) -> List[Dict]:
        """
        Run detection on a BGR image.
        Returns list of dicts with bbox, conf, class_id, label.
        """
        results = self.model.predict(
            image_bgr, conf=self.conf, iou=self.iou, device=self.device, verbose=False
        )[0]

        detections: List[Dict] = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = str(self.names.get(cls_id, str(cls_id)))

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "conf": conf,
                    "class_id": cls_id,
                    "label": label,
                }
            )

        return detections

    def predict_and_draw(self, image_bgr: np.ndarray):
        detections = self.predict(image_bgr)
        image_with_boxes = draw_detections(image_bgr.copy(), detections)
        return image_with_boxes, detections

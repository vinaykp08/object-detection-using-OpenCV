import io
import os
import sys
from typing import List, Dict

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Make project root importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from backend.model import detector

app = FastAPI(title="YOLOv11 Object Detection API")

# Allow CORS (for frontend or other clients)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model": "yolo11"}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)) -> Dict:
    """
    Upload an image and get YOLOv11 detections.
    """
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_np = np.array(image)  # RGB
    image_bgr = image_np[:, :, ::-1]  # convert to BGR

    detections = detector.predict(image_bgr)

    return {
        "filename": file.filename,
        "num_detections": len(detections),
        "detections": detections,
    }

import os
from pathlib import Path

# Project root (directory containing this file's parent)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Weights directory
WEIGHTS_DIR = PROJECT_ROOT / "weights"

# Default YOLO11 weights (COCO)
DEFAULT_WEIGHTS_PATH = WEIGHTS_DIR / "yolo11n.pt"

# Data directory (for datasets, etc.)
DATA_DIR = PROJECT_ROOT / "data"

# Ensure directories exist
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

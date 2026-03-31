import os
import sys

# Make project root importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from inference.detector import YoloV11Detector

# Create a single, global detector to reuse model in memory
detector = YoloV11Detector()

# OpenCV + YOLOv11 Object Detection System

training + inference (images, video, webcam) + FastAPI + Streamlit.

## 1️⃣5️⃣ Step-by-step: How to run everything 

From scratch:

```bash
# 1. Create project folder and files as above
# 2. Create venv
cd object_detection
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Train
python training/train_yolo11.py

# 5. Run image detection
python inference/image_detect.py --source path/to/image.jpg --show

# 6. Run video detection
python inference/video_detect.py --source path/to/video.mp4 --show

# 7. Run webcam detection
python inference/webcam_detect.py --camera-id 0 --save-video

# 8. Start FastAPI backend
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload

# 9. Start Streamlit frontend
streamlit run frontend/streamlit_app.py

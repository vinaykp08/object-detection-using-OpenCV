import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av

# Make project root importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from inference.detector import YoloV11Detector

st.set_page_config(page_title="YOLOv11 Object Detection", layout="wide")
st.title("Object Detection Using OpenCV")

detector = YoloV11Detector()

def detect_on_image(file):
    bytes_data = file.read()
    np_arr = np.frombuffer(bytes_data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    img_out, detections = detector.predict_and_draw(img)
    return img_out, detections

def detect_on_video_file(file):
    # Save to temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(file.read())
    tfile.flush()

    cap = cv2.VideoCapture(tfile.name)
    if not cap.isOpened():
        st.error("Could not open uploaded video")
        return None, None

    frames_out = []
    detections_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_out, detections = detector.predict_and_draw(frame)
        detections_count += len(detections)
        frames_out.append(frame_out)

    cap.release()

    # Show only last processed frame for preview
    last_frame = frames_out[-1] if frames_out else None
    return last_frame, detections_count

tab_image, tab_video, tab_webcam = st.tabs(["🖼 Image", "🎞 Video", "📷 Webcam"])

with tab_image:
    st.subheader("Image Detection")
    img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if img_file is not None:
        img_out, detections = detect_on_image(img_file)
        st.image(img_out, channels="BGR", caption=f"Detections: {len(detections)}")
        with st.expander("Show raw detections"):
            st.write(detections)

with tab_video:
    st.subheader("Video Detection (Full Playback)")

    vid_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if vid_file is not None:
        st.info("⏳ Processing video, please wait...")

        # Save uploaded file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(vid_file.read())
        input_path = tfile.name

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("❌ Could not open uploaded video.")
        else:
            # Read properties safely
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps == 0 or fps != fps:  # NaN check
                fps = 24.0  # fallback default

            width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Output path
            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

            # Use H264/AVC1 for browser compatibility
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress = st.progress(0)

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_out, _ = detector.predict_and_draw(frame)
                writer.write(frame_out)

                frame_idx += 1
                if total_frames > 0:
                    progress.progress(frame_idx / total_frames)

            cap.release()
            writer.release()  # IMPORTANT
            progress.empty()
            st.success("🎉 Video Processing Complete!")

            # Ensure file is readable
            if os.path.exists(out_path):
                st.video(out_path)  # Play detected video
                with open(out_path, "rb") as f:
                    st.download_button(
                        label="⬇ Download Processed Video",
                        data=f,
                        file_name="detected_video.mp4",
                        mime="video/mp4"
                    )
            else:
                st.error("❌ Processed video file missing!")

with tab_webcam:
    st.subheader("📷 Live Webcam - YOLOv11 Detection")

    detector = YoloV11Detector()

    def video_frame_callback(frame):
        img = frame.to_ndarray(format="bgr24")
        img_out, _ = detector.predict_and_draw(img)
        return av.VideoFrame.from_ndarray(img_out, format="bgr24")

    webrtc_streamer(
        key="yolo11-webcam",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1920},
                "height": {"ideal": 1080}
            },
            "audio": False
        },
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        async_processing=True,
    )

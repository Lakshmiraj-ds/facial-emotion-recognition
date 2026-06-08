import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import time
import pandas as pd

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Emotion AI Pro", page_icon="🎭", layout="wide")

st.title("🎭 Emotion AI - Pro Version")
st.markdown("Real-time Face Emotion Detection with Analytics")
st.divider()

# --- 2. LOAD MODELS ---
@st.cache_resource
def load_models():
    face_detector = YOLO(r"C:\Users\laksh\Downloads\emotion\detect\face_detect\v1\weights\best.pt")
    emotion_classifier = YOLO(r"C:\Users\laksh\Downloads\emotion\classify\emotion_classifier\v1\weights\best.pt")
    return face_detector, emotion_classifier

face_detector, emotion_classifier = load_models()
emotion_names = ["Happy", "Neutral", "Sad"]

# --- 3. SIDEBAR ---
st.sidebar.title("⚙️ Control Panel")

app_mode = st.sidebar.radio(
    "Choose Mode:",
    ["🖼️ Image/Video Upload", "📹 Live Webcam"]
)

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
frame_skip = st.sidebar.slider("Frame Skip (Speed)", 1, 10, 3)
resolution = st.sidebar.selectbox("Resolution", ["480p", "720p"])

# Resolution mapping
res_map = {
    "480p": (640, 480),
    "720p": (1280, 720)
}
resize_dim = res_map[resolution]

# Apply confidence globally
face_detector.overrides['conf'] = conf_threshold

# --- 4. SESSION STATE ---
if "webcam_active" not in st.session_state:
    st.session_state.webcam_active = False

# --- 5. ORIGINAL FUNCTION (UNCHANGED) ---
def process_frame(frame):
    detections = face_detector(frame)[0]

    if detections.boxes is None or len(detections.boxes) == 0:
        return frame

    # Extract boxes and confidence
    boxes = detections.boxes.xyxy.cpu().numpy()
    scores = detections.boxes.conf.cpu().numpy()

    # Convert boxes to (x, y, w, h) format for NMS
    bboxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        bboxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])

    # Apply NMS
    indices = cv2.dnn.NMSBoxes(
        bboxes,
        scores.tolist(),
        score_threshold=face_detector.overrides.get('conf', 0.5),
        nms_threshold=0.4
    )

    if len(indices) == 0:
        return frame

    # Loop only filtered boxes
    for i in indices.flatten():
        x, y, w, h = bboxes[i]
        x1, y1, x2, y2 = x, y, x + w, y + h

        h_img, w_img, _ = frame.shape
        y1_safe, y2_safe = max(0, y1), min(h_img, y2)
        x1_safe, x2_safe = max(0, x1), min(w_img, x2)

        face_crop = frame[y1_safe:y2_safe, x1_safe:x2_safe]

        if face_crop.size == 0:
            continue

        face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        results = emotion_classifier(face_crop_rgb, verbose=False)

        emotion_id = results[0].probs.top1
        emotion_label = emotion_names[emotion_id]

        emotion_color_map = {
            "happy": (0, 255, 0),
            "sad": (0, 0, 255),
            "neutral": (255, 255, 0)
        }

        color = emotion_color_map.get(emotion_label.lower(), (255, 255, 255))

        cv2.rectangle(frame, (x1_safe, y1_safe), (x2_safe, y2_safe), color, 2)
        cv2.putText(frame, emotion_label,
                    (x1_safe, max(y1_safe - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    return frame

# --- 6. EMOTION COUNTER ---
def count_emotions(frame):
    counts = {"Happy":0, "Neutral":0, "Sad":0}
    detections = face_detector(frame)[0]

    if len(detections.boxes) > 0:
        for box in detections.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            results = emotion_classifier(face_rgb, verbose=False)
            emotion = emotion_names[results[0].probs.top1]
            counts[emotion] += 1

    return counts

# --- 7. IMAGE / VIDEO MODE ---
if app_mode == "🖼️ Image/Video Upload":

    uploaded_file = st.file_uploader(
        "Upload Image or Video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
    )

    if uploaded_file:

        if "image" in uploaded_file.type:
            col1, col2 = st.columns(2)

            image = Image.open(uploaded_file)
            frame_rgb = np.array(image)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            with col1:
                st.image(frame_rgb, caption="Original")

            output = process_frame(frame_bgr)
            output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

            counts = count_emotions(frame_bgr)

            with col2:
                st.image(output_rgb, caption="Processed")
                st.bar_chart(pd.DataFrame.from_dict(counts, orient='index'))

        else:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())

            cap = cv2.VideoCapture(tfile.name)

            FRAME_WINDOW = st.image([])
            fps_text = st.empty()

            frame_count = 0
            start_time = time.time()

            out_path = "output.avi"
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(out_path, fourcc, 20.0, resize_dim)

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, resize_dim)

                frame_count += 1
                if frame_count % frame_skip != 0:
                    continue

                processed = process_frame(frame)
                out.write(processed)

                rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                FRAME_WINDOW.image(rgb)

                fps = frame_count / (time.time() - start_time)
                fps_text.text(f"FPS: {fps:.2f}")

            cap.release()
            out.release()

            with open(out_path, "rb") as f:
                st.download_button("⬇️ Download Processed Video", f, file_name="output.avi")

# --- 8. WEBCAM MODE ---
elif app_mode == "📹 Live Webcam":

    col1, col2 = st.columns(2)

    with col1:
        if st.button("▶️ Start"):
            st.session_state.webcam_active = True

    with col2:
        if st.button("⏹️ Stop"):
            st.session_state.webcam_active = False

    FRAME_WINDOW = st.image([])
    fps_text = st.empty()

    if st.session_state.webcam_active:
        cap = cv2.VideoCapture(0)

        frame_count = 0
        start_time = time.time()

        while st.session_state.webcam_active:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, resize_dim)

            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            processed = process_frame(frame)
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)

            FRAME_WINDOW.image(rgb)

            fps = frame_count / (time.time() - start_time)
            fps_text.text(f"FPS: {fps:.2f}")

        cap.release()
    else:
        st.info("Click Start to begin webcam")
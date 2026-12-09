
import streamlit as st
import cv2
import av
import time
from collections import deque
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🎯",
    layout="wide"
)

# Mobile-friendly CSS
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1rem;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    @media (max-width: 600px) {
        .block-container {
            padding: 1rem 0.7rem;
        }

        h1 {
            font-size: 1.4rem !important;
        }
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD YOLO MODEL
# =========================================================

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


model = load_model()


# =========================================================
# SIDEBAR SETTINGS
# =========================================================

st.sidebar.title("⚙️ Detection Settings")

camera_option = st.sidebar.selectbox(
    "Camera",
    ["Rear Camera", "Front Camera"]
)

facing_mode = (
    "environment"
    if camera_option == "Rear Camera"
    else "user"
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.45,
    step=0.05
)

image_size = st.sidebar.selectbox(
    "Image Size",
    [320, 416, 640],
    index=1
)

st.sidebar.divider()

st.sidebar.markdown("### About")
st.sidebar.write(
    "Object detection menggunakan YOLO11n "
    "dengan pretrained COCO dataset."
)

st.sidebar.write("**Supported classes:** 80 objects")

with st.sidebar.expander("View COCO Classes"):
    class_names = list(model.names.values())
    st.write(", ".join(class_names))


# =========================================================
# COMPACT STATISTICS OVERLAY
# =========================================================

def draw_compact_stats(frame, object_count, class_count, fps):

    height, width = frame.shape[:2]

    # Font menyesuaikan ukuran frame
    font_scale = max(0.35, min(0.48, width / 1000))
    thickness = 1

    text = (
        f"OBJ: {object_count}  |  "
        f"CLS: {class_count}  |  "
        f"FPS: {fps:.0f}"
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    padding_x = 9
    padding_y = 6

    box_width = text_width + padding_x * 2
    box_height = text_height + baseline + padding_y * 2

    # Posisi panel di sudut kiri atas
    x = 10
    y = 10

    # Pastikan panel tidak keluar dari frame
    box_width = min(box_width, width - 20)
    box_height = min(box_height, height - 20)

    # Background transparan
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x, y),
        (x + box_width, y + box_height),
        (20, 20, 20),
        -1
    )

    # Transparansi panel
    cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0,
        frame
    )

    # Statistik
    cv2.putText(
        frame,
        text,
        (x + padding_x, y + padding_y + text_height),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    return frame


# =========================================================
# VIDEO PROCESSING
# =========================================================

def video_frame_callback(frame):

    img = frame.to_ndarray(format="bgr24")

    # FPS calculation
    start_time = time.perf_counter()

    results = model.predict(
        source=img,
        conf=confidence,
        imgsz=image_size,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Draw bounding boxes, labels, and confidence
    annotated_frame = result.plot(
        conf=True,
        labels=True,
        boxes=True
    )

    # Count detected objects and classes
    object_count = 0
    class_count = 0

    if result.boxes is not None and len(result.boxes) > 0:

        object_count = len(result.boxes)

        detected_classes = set(
            int(cls)
            for cls in result.boxes.cls.tolist()
        )

        class_count = len(detected_classes)

    # Calculate FPS
    elapsed = time.perf_counter() - start_time

    if not hasattr(video_frame_callback, "fps_history"):
        video_frame_callback.fps_history = deque(maxlen=10)

    if elapsed > 0:
        video_frame_callback.fps_history.append(1 / elapsed)

    fps = (
        sum(video_frame_callback.fps_history)
        / len(video_frame_callback.fps_history)
    )

    # Draw compact statistics
    annotated_frame = draw_compact_stats(
        annotated_frame,
        object_count,
        class_count,
        fps
    )

    return av.VideoFrame.from_ndarray(
        annotated_frame,
        format="bgr24"
    )


# =========================================================
# MAIN INTERFACE
# =========================================================

st.title("🎯 Real-Time Object Detection")

st.write(
    "Arahkan kamera ke berbagai objek dan lihat bagaimana "
    "AI mengenali objek secara langsung."
)

st.info(
    "💡 Tips: Pastikan pencahayaan cukup dan objek terlihat jelas "
    "agar hasil deteksi lebih optimal."
)

# WebRTC camera
webrtc_ctx = webrtc_streamer(
    key="yolo-object-detection",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={
        "video": {
            "facingMode": {
                "ideal": facing_mode
            },
            "width": {"ideal": 640},
            "height": {"ideal": 480}
        },
        "audio": False
    },
    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    },
    async_processing=True
)

st.caption(
    "Gunakan tombol START untuk memulai kamera. "
    "Untuk mengganti kamera depan/belakang, STOP terlebih dahulu."
)

st.divider()

st.markdown("### 🔍 How It Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**1. Capture**")
    st.write("Kamera menangkap gambar secara real-time.")

with col2:
    st.markdown("**2. Detection**")
    st.write("YOLO memproses gambar dan mengenali objek.")

with col3:
    st.markdown("**3. Recognition**")
    st.write("AI menampilkan bounding box, label, dan confidence.")


import streamlit as st
import cv2
import av
import time
import threading

from collections import Counter
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Object Detection",
    page_icon="🎯",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        color: gray;
        margin-bottom: 25px;
    }

    .info-card {
        padding: 15px;
        border-radius: 10px;
        background-color: rgba(128,128,128,0.08);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🎯 AI Object Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Real-Time Computer Vision using YOLO11n & COCO Dataset'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

with st.spinner("Loading YOLO11n model..."):
    model = load_model()

inference_lock = threading.Lock()

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Detection Settings")

st.sidebar.subheader("Camera")

camera_mode = st.sidebar.selectbox(
    "Select Camera",
    [
        "Rear Camera (Back)",
        "Front Camera (Selfie)"
    ]
)

facing_mode = (
    "environment"
    if camera_mode == "Rear Camera (Back)"
    else "user"
)

st.sidebar.caption(
    "If the camera does not change, press STOP "
    "before selecting another camera and press START again."
)

st.sidebar.divider()

st.sidebar.subheader("Detection Parameters")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.45,
    step=0.05,
    help="Minimum confidence required to display a detection."
)

image_size = st.sidebar.selectbox(
    "Inference Image Size",
    [320, 416, 640],
    index=1
)

st.sidebar.divider()

st.sidebar.markdown("### 🤖 Model Information")
st.sidebar.write("**Model:** YOLO11n")
st.sidebar.write("**Dataset:** COCO")
st.sidebar.write("**Classes:** 80")
st.sidebar.write("**Task:** Object Detection")

# ==========================================
# VIDEO PROCESSING
# ==========================================

def video_frame_callback(frame):

    start_time = time.time()

    img = frame.to_ndarray(format="bgr24")

    # YOLO inference
    with inference_lock:
        results = model.predict(
            source=img,
            conf=confidence,
            imgsz=image_size,
            device="cpu",
            verbose=False
        )

    result = results[0]

    # Draw bounding boxes, labels, and confidence
    annotated = result.plot(
        conf=True,
        labels=True,
        boxes=True
    )

    # Object statistics
    if result.boxes is not None and len(result.boxes) > 0:

        class_ids = result.boxes.cls.cpu().tolist()

        class_names = [
            model.names[int(cls)]
            for cls in class_ids
        ]

        object_counts = Counter(class_names)

        total_objects = len(class_names)
        total_classes = len(object_counts)

    else:
        object_counts = Counter()
        total_objects = 0
        total_classes = 0

    # FPS calculation
    elapsed = time.time() - start_time

    fps = 1 / elapsed if elapsed > 0 else 0

    # ======================================
    # DRAW INFORMATION PANEL
    # ======================================

    panel_height = 105

    cv2.rectangle(
        annotated,
        (10, 10),
        (290, panel_height),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        annotated,
        f"Objects: {total_objects}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated,
        f"Classes: {total_classes}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated,
        f"FPS: {fps:.1f}",
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    return av.VideoFrame.from_ndarray(
        annotated,
        format="bgr24"
    )

# ==========================================
# MAIN INTERFACE
# ==========================================

left_col, right_col = st.columns(
    [3, 1],
    gap="large"
)

with left_col:

    st.subheader("📷 Live Camera Detection")

    ctx = webrtc_streamer(
        key="yolo-object-detection",
        mode=WebRtcMode.SENDRECV,

        video_frame_callback=video_frame_callback,

        media_stream_constraints={
            "video": {
                "facingMode": {
                    "ideal": facing_mode
                },
                "width": {
                    "ideal": 640
                },
                "height": {
                    "ideal": 480
                }
            },
            "audio": False
        },

        async_processing=True,

        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        }
    )

    st.caption(
        "Press START to activate your camera. "
        "Allow camera permissions when requested."
    )

with right_col:

    st.subheader("🤖 AI Model")

    st.metric(
        label="Model",
        value="YOLO11n"
    )

    st.metric(
        label="Dataset",
        value="COCO"
    )

    st.metric(
        label="Object Classes",
        value="80"
    )

    st.divider()

    st.markdown("**Detection Features**")

    st.write("✅ Real-time detection")
    st.write("✅ Bounding boxes")
    st.write("✅ Confidence scores")
    st.write("✅ Object counting")
    st.write("✅ Multiple object classes")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    ### 💡 Try It Yourself!

    1. Press **START** to activate the camera.
    2. Allow camera access in your browser.
    3. Show different objects to the camera.
    4. Observe the AI detecting objects in real-time.
    5. Try changing the confidence threshold.

    **Can you find all 80 object classes?**

    ---
    <div style="text-align:center; color:gray;">
        Computer Vision Demonstration | YOLO11n + Streamlit
    </div>
    """,
    unsafe_allow_html=True
)

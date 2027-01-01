import streamlit as st
import tempfile
from pathlib import Path

from detection.detect_audio import detect_audio
from detection.detect_video import detect_video
from detection.detect_av import detect_av


# PAGE CONFIGURATION
st.set_page_config(
    page_title="DEEPTRACE | Deepfake Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1c, #111a32);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #0b1224;
    border-right: 1px solid #26365c;
}

h1, h2, h3 {
    color: #ffffff;
}

p, label {
    color: #c5d0e8;
}

.hero {
    padding: 45px 35px;
    border-radius: 20px;
    background: linear-gradient(120deg, #14264b, #28205b);
    border: 1px solid #394d87;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    font-size: 18px;
    color: #c7d5f5;
}

.card {
    background: #111d36;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #263d68;
    min-height: 190px;
    margin-bottom: 15px;
}

.card h3 {
    color: #7da8ff;
}

.card p {
    color: #c5d0e8;
}

.stButton > button {
    background: linear-gradient(90deg, #2864df, #7048d9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #397cff, #895fff);
    color: white;
}

[data-testid="stFileUploader"] {
    background: #111d36;
    border: 1px dashed #526da8;
    border-radius: 12px;
    padding: 15px;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    background: #142440;
    border: 1px solid #38598d;
    text-align: center;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #8293b8;
    padding: 30px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# HELPER FUNCTION
def run_detection(detector, uploaded_file):
    suffix = Path(uploaded_file.name).suffix

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:
        result = detector(temp_path)
        return result
    finally:
        Path(temp_path).unlink(missing_ok=True)


# DISPLAY RESULTS
def display_result(result):
    prediction = result["prediction"]
    real_score = result["real_probability"]
    fake_score = result["fake_probability"]

    st.markdown("---")

    if prediction == "FAKE":
        st.error("⚠️ Potentially Manipulated Media Detected")
    else:
        st.success("✅ Classified as REAL")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Real Probability", f"{real_score:.2f}%")

    with col2:
        st.metric("Fake Probability", f"{fake_score:.2f}%")

    st.progress(min(max(fake_score / 100, 0.0), 1.0))

    st.caption(
        "This is an AI-based screening result, not proof of authenticity."
    )


# SIDEBAR
st.sidebar.markdown("## 🔍 DEEPTRACE")
st.sidebar.caption("AI-Powered Media Forensics")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Audio Detection",
        "Video Detection",
        "Multimodal Detection",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Deepfake Detection System")
st.sidebar.caption("Built with Python & PyTorch")


# DASHBOARD
if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>DEEPTRACE</h1>
        <p>AI-Powered Deepfake Detection & Media Forensics</p>
        <p>Analyze digital media and identify potentially manipulated content
        using deep learning.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Detection Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="card">
            <h3>🎧 Audio Detection</h3>
            <p>Analyze audio recordings using deep learning
            to identify potentially synthetic or manipulated speech.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <h3>🎬 Video Detection</h3>
            <p>Examine video frames using computer vision
            to identify potential visual manipulation.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="card">
            <h3>🧠 Multimodal Analysis</h3>
            <p>Combine audio and visual information
            for experimental deepfake screening.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## Technology Stack")

    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.info("Python")
    tech2.info("PyTorch")
    tech3.info("OpenCV")
    tech4.info("Streamlit")

    st.markdown("""
    <div class="footer">
        DEEPTRACE | Deepfake Detection & Media Forensics
    </div>
    """, unsafe_allow_html=True)


# AUDIO DETECTION
elif page == "Audio Detection":

    st.markdown("## 🎧 Audio Deepfake Detection")
    st.write("Upload an audio file to analyze its authenticity.")

    uploaded_file = st.file_uploader(
        "Upload Audio",
        type=["wav", "mp3", "flac"]
    )

    if uploaded_file:
        st.audio(uploaded_file)

        if st.button("🔍 Analyze Audio"):
            with st.spinner("Analyzing audio..."):
                try:
                    result = run_detection(detect_audio, uploaded_file)
                    display_result(result)
                except Exception as e:
                    st.error(f"Detection failed: {e}")


# VIDEO DETECTION
elif page == "Video Detection":

    st.markdown("## 🎬 Video Deepfake Detection")
    st.write("Upload a video file to analyze its visual content.")

    uploaded_file = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_file:
        st.video(uploaded_file)

        if st.button("🔍 Analyze Video"):
            with st.spinner("Analyzing video frames..."):
                try:
                    result = run_detection(detect_video, uploaded_file)
                    display_result(result)
                except Exception as e:
                    st.error(f"Detection failed: {e}")


# MULTIMODAL DETECTION
elif page == "Multimodal Detection":

    st.markdown("## 🧠 Multimodal Deepfake Detection")

    st.write(
        "Analyze both audio and video information from a single video file."
    )

    st.warning(
        "The multimodal model is experimental. Its results should not "
        "be treated as proof that media is real or fake."
    )

    uploaded_file = st.file_uploader(
        "Upload Video for Multimodal Analysis",
        type=["mp4", "avi", "mov"],
        key="multimodal_upload"
    )

    if uploaded_file:
        st.video(uploaded_file)

        if st.button("🔍 Analyze Media"):
            with st.spinner("Analyzing audio and video..."):
                try:
                    result = run_detection(detect_av, uploaded_file)
                    display_result(result)
                except Exception as e:
                    st.error(f"Detection failed: {e}")


# ABOUT PROJECT
elif page == "About Project":

    st.markdown("## About DEEPTRACE")

    st.markdown("""
    DEEPTRACE is an AI-powered deepfake detection and media forensics
    project designed to analyze digital audio and video.

    ### Project Objectives

    - Identify potentially manipulated audio.
    - Detect potential visual manipulation in videos.
    - Experiment with multimodal audio-video analysis.
    - Present model predictions through an interactive web interface.

    ### Technologies Used

    - Python
    - PyTorch
    - CNN-LSTM
    - ResNet18
    - OpenCV
    - Librosa
    - FFmpeg
    - Streamlit

    ### Important Note

    DEEPTRACE is an experimental detection system. Model predictions
    are probabilistic and should not be considered definitive proof
    of media authenticity.
    """)

    st.markdown("---")
    st.info("Developed as a Deep Learning and Media Forensics project.")


# FOOTER
st.markdown("""
<div class="footer">
    DEEPTRACE © 2026 | AI-Powered Deepfake Detection
</div>
""", unsafe_allow_html=True)
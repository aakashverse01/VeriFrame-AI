
import os
import re
import sys
import tempfile
import subprocess
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import streamlit as st
import cv2
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ==========================================================
# 1. APP CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="VeriFrame AI | Video Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================================
# 2. PREMIUM UI DESIGN
# ==========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

.stApp {
    background:
        radial-gradient(
            ellipse at 10% 0%,
            rgba(79,70,229,.18),
            transparent 35%
        ),
        radial-gradient(
            ellipse at 90% 20%,
            rgba(14,165,233,.10),
            transparent 35%
        ),
        #080D19;

    color: #F8FAFC;
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F8FAFC !important;
    letter-spacing: -0.7px;
}

p {
    color: #B9C6DB;
}

.brand {
    font-size: 26px;
    font-weight: 900;
    letter-spacing: -1px;
    color: #FFFFFF;
}

.brand span {
    color: #818CF8;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 85px 35px;
    margin: 28px 0 35px;
    text-align: center;
    border: 1px solid rgba(129,140,248,.28);
    border-radius: 28px;

    background:
        radial-gradient(
            circle at 50% 0%,
            rgba(99,102,241,.30),
            transparent 55%
        ),
        linear-gradient(145deg, #151F36, #0D1526);

    box-shadow: 0 25px 80px rgba(0,0,0,.25);
}

.hero .eyebrow {
    display: inline-block;
    padding: 9px 17px;
    border: 1px solid rgba(165,180,252,.30);
    border-radius: 30px;
    background: rgba(99,102,241,.12);
    color: #A5B4FC;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    font-size: clamp(42px, 6vw, 70px);
    font-weight: 900;
    letter-spacing: -3px;
    margin: 25px 0 15px;

    background: linear-gradient(
        90deg,
        #FFFFFF,
        #A5B4FC,
        #67E8F9
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero .tagline {
    color: #C5D0E5;
    font-size: 17px;
    max-width: 680px;
    margin: auto;
    line-height: 1.9;
}

.feature {
    background: linear-gradient(
        145deg,
        #17243A,
        #101A2C
    );

    border: 1px solid #293B59;
    padding: 27px;
    border-radius: 19px;
    min-height: 190px;
    transition: all .25s ease;
}

.feature:hover {
    transform: translateY(-5px);
    border-color: #818CF8;
    box-shadow: 0 15px 35px rgba(79,70,229,.13);
}

.feature-icon {
    font-size: 29px;
    margin-bottom: 15px;
}

.feature h3 {
    color: #A5B4FC !important;
    font-size: 19px;
    font-weight: 800;
}

.feature p {
    color: #B9C6DB;
    line-height: 1.8;
    font-size: 14px;
}

.section-heading {
    color: #F8FAFC;
    font-size: 30px;
    font-weight: 850;
    margin: 15px 0;
}

.muted {
    color: #A9B8D0;
    font-size: 15px;
    line-height: 1.8;
}

div.stButton > button {
    border: 1px solid #35425D;
    border-radius: 12px;
    background: #17233A;
    color: #F1F5FF;
    font-weight: 700;
    min-height: 45px;
    transition: all .2s ease;
}

div.stButton > button:hover {
    background: #293B5D;
    border-color: #818CF8;
    color: white;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(
        100deg,
        #4F46E5,
        #6366F1
    );

    border: none;
    color: white;
    min-height: 53px;
    font-size: 16px;
    box-shadow: 0 8px 25px rgba(79,70,229,.25);
}

div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(
        100deg,
        #6366F1,
        #818CF8
    );
}

[data-testid="stMetric"] {
    background: #131E31;
    border: 1px solid #293852;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stFileUploader"] {
    background: #111A2C;
    border: 1px solid #293852;
    border-radius: 15px;
    padding: 12px;
}

[data-testid="stDownloadButton"] button {
    border-radius: 12px;
    background: #4F46E5;
    color: white;
    border: none;
    min-height: 45px;
}

hr {
    border-color: #293852;
}

@media (max-width: 700px) {
    .hero {
        padding: 55px 18px;
    }

    .hero h1 {
        letter-spacing: -1.5px;
    }

    .brand {
        font-size: 20px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. DEEPFAKE DETECTOR
# ==========================================================

def run_detector(video_path):

    executable = (
        "deepfake-detect.exe"
        if os.name == "nt"
        else "deepfake-detect"
    )

    local_executable = os.path.join(
        os.path.dirname(sys.executable),
        executable
    )

    command = (
        local_executable
        if os.path.isfile(local_executable)
        else executable
    )

    try:
        result = subprocess.run(
            [command, video_path],
            capture_output=True,
            text=True,
            timeout=900,
            check=False
        )

    except FileNotFoundError:
        raise RuntimeError(
            "deepfake-detect command was not found. "
            "Install the detector in the same Python environment "
            "used to run Streamlit."
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            "Detector timed out. Try a shorter video."
        )

    output = (
        (result.stdout or "") +
        "\n" +
        (result.stderr or "")
    ).strip()

    if not output:
        raise RuntimeError(
            "Detector returned empty output."
        )

    if re.search(
        r"no face found|no faces found|no face detected",
        output,
        re.I
    ):
        return {
            "label": "INCONCLUSIVE",
            "score": None,
            "raw_output": output,
            "note": (
                "No face was detected in sampled frames. "
                "No authenticity verdict is issued."
            )
        }

    match = re.search(
        r"\b(REAL|FAKE)\s+score\s*=\s*([0-9]*\.?[0-9]+)",
        output,
        re.I
    )

    if not match:
        raise RuntimeError(
            "Detector output could not be interpreted. "
            "Check the detector output for its actual format.\n"
            + output[-1500:]
        )

    label = match.group(1).upper()
    score = float(match.group(2))

    if not 0 <= score <= 1:
        raise RuntimeError(
            "Invalid model score returned."
        )

    return {
        "label": label,
        "score": score,
        "raw_output": output,
        "note": (
            "Raw model score from the pretrained detector. "
            "It is not a guarantee or independently measured accuracy."
        )
    }


# ==========================================================
# 4. PDF REPORT GENERATOR
# ==========================================================

def create_pdf_report(data):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="BrandTitle",
        parent=styles["Title"],
        fontSize=23,
        leading=28,
        textColor=colors.HexColor("#4338CA"),
        alignment=TA_CENTER,
        spaceAfter=10
    ))

    styles.add(ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontSize=12,
        textColor=colors.HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=22
    ))

    styles.add(ParagraphStyle(
        name="ReportSection",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#312E81"),
        spaceBefore=17,
        spaceAfter=10
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=15,
        textColor=colors.HexColor("#334155"),
        wordWrap="CJK"
    ))

    story = []

    story.append(
        Paragraph(
            "VERIFRAME AI",
            styles["BrandTitle"]
        )
    )

    story.append(
        Paragraph(
            "VIDEO AUTHENTICITY ANALYSIS REPORT",
            styles["ReportSubtitle"]
        )
    )

    story.append(
        Paragraph(
            "Generated: " +
            datetime.now().strftime("%d %B %Y, %I:%M %p"),
            styles["ReportBody"]
        )
    )

    def section(title):
        story.append(
            Paragraph(title, styles["ReportSection"])
        )

    def info_table(rows):

        table_data = []

        for key, value in rows:

            table_data.append([
                Paragraph(
                    escape(str(key)),
                    styles["ReportBody"]
                ),
                Paragraph(
                    escape(str(value)),
                    styles["ReportBody"]
                )
            ])

        table = Table(
            table_data,
            colWidths=[190, 305],
            hAlign="LEFT"
        )

        table.setStyle(TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#EEF2FF")
            ),
            (
                "ROWBACKGROUNDS",
                (0, 0),
                (-1, -1),
                [colors.white, colors.HexColor("#F8FAFC")]
            ),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            (
                "LINEBELOW",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#E2E8F0")
            )
        ]))

        story.append(table)

    section("1. Video Information")

    info_table([
        ("File Name", data["filename"]),
        ("File Size", f'{data["size_mb"]:.2f} MB'),
        ("Duration", f'{data["duration"]:.2f} seconds'),
        ("Frame Rate", f'{data["fps"]:.2f} FPS'),
        ("Resolution", f'{data["width"]} x {data["height"]}'),
        ("Total Video Frames", data["total_frames"])
    ])

    section("2. Detector Result")

    score_text = (
        "Not available"
        if data["score"] is None
        else f'{data["score"]:.4f} (raw model score)'
    )

    info_table([
        ("Verdict", data["label"]),
        ("Model Score", score_text),
        ("Detector", "deepfake-detect"),
        ("Architecture", "CLIP ViT-L/14 + classification head"),
        ("Result Note", data["note"])
    ])

    section("3. Frame Analysis")

    info_table([
        ("Frames Extracted", data["extracted_count"]),
        ("Average Brightness", f'{data["avg_brightness"]:.2f}/255'),
        ("Average Sharpness", f'{data["avg_sharpness"]:.2f}'),
        ("Low-Light Frames", data["low_light_count"]),
        ("Low-Sharpness Frames", data["low_sharpness_count"]),
        (
            "Sampled Timestamps",
            ", ".join(
                f"{x:.2f}s"
                for x in data["timestamps"]
            )
        )
    ])

    section("4. Model and Dataset Provenance")

    info_table([
        ("Visual Backbone", "CLIP ViT-L/14"),
        ("Published Training Dataset", "FaceForensics++ (C23)"),
        ("Published External Evaluation", "Celeb-DF v2"),
        ("Local Fine-Tuning", "Not performed"),
        ("Independent Evaluation", "Not yet performed")
    ])

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "<b>Important:</b> This is an automated model estimate, "
            "not proof of authenticity. A model score is not the same "
            "as calibrated probability or accuracy. Performance can "
            "vary with video quality, face visibility, compression "
            "and manipulation type. An INCONCLUSIVE result means "
            "no reliable verdict was produced.",
            styles["ReportBody"]
        )
    )

    story.append(Spacer(1, 22))

    story.append(
        Paragraph(
            "VeriFrame AI | Video Authenticity Analysis",
            styles["ReportSubtitle"]
        )
    )

    doc.build(story)

    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes


# ==========================================================
# 5. NAVIGATION
# ==========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"


def navigate(page):
    st.session_state.page = page
    st.rerun()


logo, home, analyze, about = st.columns(
    [3, 1, 1.4, 1],
    vertical_alignment="center"
)

with logo:
    st.html(
        '<div class="brand">◈ VeriFrame <span>AI</span></div>'
    )

with home:
    if st.button("Home", use_container_width=True):
        navigate("Home")

with analyze:
    if st.button("Analyze Video", use_container_width=True):
        navigate("Analyze")

with about:
    if st.button("About", use_container_width=True):
        navigate("About")

st.divider()


# ==========================================================
# 6. HOME PAGE
# ==========================================================

if st.session_state.page == "Home":

    st.html("""
    <div class="hero">

        <div class="eyebrow">
            ✦ AI POWERED VIDEO INTELLIGENCE
        </div>

        <h1>VeriFrame AI</h1>

        <p class="tagline">
            An intelligent video analysis platform designed
            to examine digital content, analyze visual frames
            and identify potential signs of manipulation
            using artificial intelligence and computer vision.
        </p>

    </div>
    """)

    st.html(
        '<div class="section-heading">Powerful Analysis Tools</div>'
    )

    st.html(
        '<p class="muted">Everything you need to inspect video content in one place.</p>'
    )

    left, middle, right = st.columns(3)

    with left:
        st.html("""
        <div class="feature">
            <div class="feature-icon">🎬</div>
            <h3>Video Inspection</h3>
            <p>
                Upload and inspect video files with
                detailed metadata and video preview.
            </p>
        </div>
        """)

    with middle:
        st.html("""
        <div class="feature">
            <div class="feature-icon">🔍</div>
            <h3>Frame Intelligence</h3>
            <p>
                Extract representative frames and
                examine brightness, sharpness and quality.
            </p>
        </div>
        """)

    with right:
        st.html("""
        <div class="feature">
            <div class="feature-icon">🤖</div>
            <h3>AI Detection</h3>
            <p>
                Use a pretrained CLIP-based detector
                to assess potential video manipulation.
            </p>
        </div>
        """)

    st.write("")
    st.write("")

    a, b, c = st.columns([1, 2, 1])

    with b:
        if st.button(
            "🚀 Start Video Analysis",
            type="primary",
            use_container_width=True
        ):
            navigate("Analyze")

    st.write("")
    st.divider()

    st.html("""
    <div style="
        text-align:center;
        color:#8190A8;
        font-size:13px;
    ">
        Intelligent Video Analysis · Computer Vision · AI
    </div>
    """)

    st.caption(
        "AI-generated results are estimates and should not "
        "be treated as definitive proof of authenticity."
    )


# ==========================================================
# 7. ANALYZE PAGE
# ==========================================================

elif st.session_state.page == "Analyze":

    st.html(
        '<div class="section-heading">Video Analysis Studio</div>'
    )

    st.html("""
    <p class="muted">
        Upload a video to inspect its properties,
        frames and run the pretrained detector.
    </p>
    """)

    uploaded_video = st.file_uploader(
        "Select a video file",
        type=["mp4", "avi", "mov"],
        key="video_file"
    )

    if uploaded_video is not None:

        size_mb = uploaded_video.size / (1024 * 1024)

        if size_mb > 200:
            st.error("Please upload a video under 200 MB.")
            st.stop()

        st.success("Video ready for analysis")

        info1, info2 = st.columns(2)

        with info1:
            st.write("**File name:**", uploaded_video.name)

        with info2:
            st.write("**File size:**", f"{size_mb:.2f} MB")

        st.subheader("Video Preview")

        st.video(uploaded_video)

        if st.button(
            "Run Deepfake Analysis",
            type="primary",
            use_container_width=True
        ):

            temp_path = None
            cap = None

            try:

                suffix = (
                    os.path.splitext(uploaded_video.name)[1].lower()
                    or ".mp4"
                )

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(uploaded_video.getbuffer())
                    temp_path = temp_file.name

                with st.spinner(
                    "Running pretrained CLIP detector and frame analysis..."
                ):

                    cap = cv2.VideoCapture(temp_path)

                    if not cap.isOpened():
                        raise ValueError(
                            "Unable to read the uploaded video. "
                            "Check its format or file integrity."
                        )

                    fps = cap.get(cv2.CAP_PROP_FPS)

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    width = int(
                        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    )

                    height = int(
                        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    )

                    if (
                        fps <= 0
                        or total_frames <= 0
                        or width <= 0
                        or height <= 0
                    ):
                        raise ValueError(
                            "Invalid video metadata."
                        )

                    duration = total_frames / fps

                    indices = np.linspace(
                        0,
                        total_frames - 1,
                        min(8, total_frames),
                        dtype=int
                    )

                    frames = []
                    timestamps = []
                    metrics = []

                    for index in indices:

                        cap.set(
                            cv2.CAP_PROP_POS_FRAMES,
                            int(index)
                        )

                        success, frame = cap.read()

                        if not success:
                            continue

                        gray = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2GRAY
                        )

                        metrics.append({
                            "brightness": float(np.mean(gray)),
                            "sharpness": float(
                                cv2.Laplacian(
                                    gray,
                                    cv2.CV_64F
                                ).var()
                            )
                        })

                        rgb = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )

                        frames.append(
                            cv2.resize(rgb, (320, 180))
                        )

                        timestamps.append(index / fps)

                    if not frames:
                        raise ValueError(
                            "No usable frames were extracted."
                        )

                    cap.release()
                    cap = None

                    detector_result = run_detector(temp_path)

                # ------------------------------------------
                # DETECTION RESULT
                # ------------------------------------------

                st.success("Analysis completed")

                st.subheader("Detection Result")

                if detector_result["label"] == "FAKE":
                    st.error("Model Verdict: FAKE")

                elif detector_result["label"] == "REAL":
                    st.success("Model Verdict: REAL")

                else:
                    st.warning("Result: INCONCLUSIVE")

                if detector_result["score"] is not None:
                    st.metric(
                        "Raw Model Score",
                        f'{detector_result["score"]:.4f}'
                    )

                st.caption(detector_result["note"])

                with st.expander("Detector Output Details"):
                    st.code(
                        detector_result["raw_output"]
                        or "No output returned."
                    )

                # ------------------------------------------
                # VIDEO PROPERTIES
                # ------------------------------------------

                st.subheader("Video Properties")

                m1, m2, m3, m4 = st.columns(4)

                m1.metric("Duration", f"{duration:.1f} sec")
                m2.metric("Frame Rate", f"{fps:.1f} FPS")
                m3.metric("Resolution", f"{width} × {height}")
                m4.metric("Total Frames", total_frames)

                # ------------------------------------------
                # EXTRACTED FRAMES
                # ------------------------------------------

                st.subheader("Extracted Video Frames")

                columns = st.columns(4)

                for i, frame in enumerate(frames):

                    with columns[i % 4]:

                        st.image(
                            frame,
                            caption=(
                                f"Frame {i + 1} • "
                                f"{timestamps[i]:.1f}s"
                            ),
                            use_container_width=True
                        )

                # ------------------------------------------
                # FRAME QUALITY
                # ------------------------------------------

                avg_brightness = float(
                    np.mean([
                        item["brightness"]
                        for item in metrics
                    ])
                )

                avg_sharpness = float(
                    np.mean([
                        item["sharpness"]
                        for item in metrics
                    ])
                )

                low_light_count = sum(
                    item["brightness"] < 50
                    for item in metrics
                )

                low_sharpness_count = sum(
                    item["sharpness"] < 100
                    for item in metrics
                )

                st.subheader("Frame Quality Analysis")

                q1, q2, q3, q4 = st.columns(4)

                q1.metric(
                    "Avg. Brightness",
                    f"{avg_brightness:.1f}/255"
                )

                q2.metric(
                    "Avg. Sharpness",
                    f"{avg_sharpness:.1f}"
                )

                q3.metric(
                    "Low-Light Frames",
                    low_light_count
                )

                q4.metric(
                    "Low-Sharpness Frames",
                    low_sharpness_count
                )

                st.caption(
                    "Brightness and sharpness describe visual "
                    "quality only. They do not determine authenticity."
                )

                # ------------------------------------------
                # PDF REPORT
                # ------------------------------------------

                report_data = {
                    "filename": uploaded_video.name,
                    "size_mb": size_mb,
                    "duration": duration,
                    "fps": fps,
                    "width": width,
                    "height": height,
                    "total_frames": total_frames,
                    "label": detector_result["label"],
                    "score": detector_result["score"],
                    "note": detector_result["note"],
                    "extracted_count": len(frames),
                    "avg_brightness": avg_brightness,
                    "avg_sharpness": avg_sharpness,
                    "low_light_count": low_light_count,
                    "low_sharpness_count": low_sharpness_count,
                    "timestamps": timestamps
                }

                pdf_report = create_pdf_report(report_data)

                st.subheader("Analysis Report")

                st.download_button(
                    label="📄 Download PDF Analysis Report",
                    data=pdf_report,
                    file_name="VeriFrame_Analysis_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

            except Exception as error:

                st.error(
                    f"Video analysis failed: {error}"
                )

            finally:

                if cap is not None:
                    cap.release()

                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass


# ==========================================================
# 8. ABOUT PAGE
# ==========================================================

elif st.session_state.page == "About":

    st.html(
        '<div class="section-heading">About VeriFrame AI</div>'
    )

    st.html("""
    <div class="feature">

        <h3>Intelligent Video Analysis Platform</h3>

        <p>
            VeriFrame AI is a video analysis application
            combining computer vision with a pretrained
            CLIP-based deepfake detection model.
        </p>

        <p>
            The platform supports video uploading,
            metadata inspection, frame extraction,
            visual quality analysis, authenticity scoring
            and PDF report generation.
        </p>

    </div>
    """)

    st.subheader("Technology Stack")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Interface:** Streamlit")
        st.write("**Programming Language:** Python")
        st.write("**Video Processing:** OpenCV")
        st.write("**Deep Learning:** PyTorch + CLIP")

    with col2:
        st.write("**Detection Package:** deepfake-detect")
        st.write("**Visual Backbone:** CLIP ViT-L/14")
        st.write("**PDF Generation:** ReportLab")
        st.write("**Numerical Processing:** NumPy")

    st.warning(
        "This project integrates a published pretrained detector. "
        "Local fine-tuning and independent evaluation must be "
        "performed separately before claiming project-trained metrics."
    )


# ==========================================================
# 9. FOOTER
# ==========================================================

st.divider()

st.html("""
<div style="
    text-align:center;
    color:#8190A8;
    font-size:13px;
    padding:12px;
">
    © 2026 VeriFrame AI |
    AI-Powered Video Authenticity Analysis
</div>
""")

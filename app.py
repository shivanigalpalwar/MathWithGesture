
import streamlit as st
import cv2
import cvzone
import numpy as np
import threading
import av
from google.genai import types

from PIL import Image
from google import genai
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Math with Gestures using AI",
    page_icon="🧮",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f8fc;
}

.block-container {
    padding-top: 1.5rem;
}

.main-title {
    background: linear-gradient(90deg, #151515, #343434);
    color: white;
    padding: 22px;
    text-align: center;
    border-radius: 10px;
    font-size: 30px;
    font-weight: bold;
    margin-bottom: 25px;
}

.section-title {
    font-size: 24px;
    font-weight: bold;
    color: #FFFFFF;
    margin-bottom: 12px;
}

.answer-box {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e1e4ec;
    min-height: 350px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

.instruction {
    background-color: #eef4ff;
    padding: 15px;
    border-radius: 10px;
    margin-top: 20px;
    color: #253858;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SHARED STATE
# --------------------------------------------------

class SharedState:

    def __init__(self):
        self.lock = threading.Lock()
        self.answer = ""
        self.status = "Draw a mathematical problem to get started."
        self.processing = False


if "shared_state" not in st.session_state:
    st.session_state.shared_state = SharedState()

shared_state = st.session_state.shared_state


# --------------------------------------------------
# GEMINI FUNCTION
# --------------------------------------------------

def solve_with_gemini(canvas, api_key):

    try:
        cv2.imwrite("debug_gemini_input.png", canvas)
        print("Canvas shape:", canvas.shape)
        print("Drawing pixels:", np.count_nonzero(canvas))
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=5,
                    initial_delay=2.0,
                    max_delay=30.0,
                    http_status_codes=[408, 429, 500, 502, 503, 504]
                )
            )
        )

        for model in client.models.list():
            if "generateContent" in (model.supported_actions or []):
                print("Available model:", model.name)

        # Convert OpenCV BGR image into RGB
        # Find the actual drawing area
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

        _, mask = cv2.threshold(
            gray, 10, 255, cv2.THRESH_BINARY
        )

        points = cv2.findNonZero(mask)

        if points is None:
            raise ValueError("No drawing detected. Please draw something first.")

        # Get drawing boundaries
        x, y, w, h = cv2.boundingRect(points)

        # Add padding around the drawing
        padding = 30

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(canvas.shape[1], x + w + padding)
        y2 = min(canvas.shape[0], y + h + padding)

        # Crop and enlarge the drawing
        cropped_canvas = canvas[y1:y2, x1:x2]

        enlarged_canvas = cv2.resize(
            cropped_canvas,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        # Convert to RGB
        rgb_canvas = cv2.cvtColor(
            enlarged_canvas, cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb_canvas)

        # Save for verification
        cv2.imwrite("debug_gemini_input.png", enlarged_canvas)

        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=[
                """
                Analyze the handwritten mathematical problem
                in this image.

                Solve it accurately and explain the steps.
                If the drawing is unclear, ask the user to
                write it more clearly.
                """,
                pil_image
            ]
        )

        answer = response.text

        with shared_state.lock:
            shared_state.answer = answer or "No answer was returned."
            shared_state.status = "Solution generated successfully."
            shared_state.processing = False

    except Exception as e:

        with shared_state.lock:
            shared_state.answer = ""
            shared_state.status = f"Gemini Error: {str(e)}"
            shared_state.processing = False


# --------------------------------------------------
# HAND TRACKING VIDEO PROCESSOR
# --------------------------------------------------

class GestureProcessor(VideoProcessorBase):

    def __init__(self, api_key):

        from cvzone.HandTrackingModule import HandDetector

        self.api_key = api_key

        self.detector = HandDetector(
            staticMode=False,
            maxHands=1,
            modelComplexity=1,
            detectionCon=0.7,
            minTrackCon=0.5
        )

        self.prev_pos = None
        self.canvas = None
        self.solve_latched = False

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        # Flip webcam image horizontally
        img = cv2.flip(img, 1)

        if self.canvas is None:
            self.canvas = np.zeros_like(img)

        # Detect hands
        hands, img = self.detector.findHands(
            img,
            draw=True,
            flipType=True
        )

        if hands:

            hand = hands[0]

            lmList = hand["lmList"]

            fingers = self.detector.fingersUp(hand)
            print("Detected fingers:", fingers)

            # --------------------------------------
            # DRAWING GESTURE
            # --------------------------------------

            if fingers[1] == 1 and fingers[2] == 0:

                current_pos = tuple(lmList[8][0:2])

                if self.prev_pos is not None:

                    cv2.line(
                        self.canvas,
                        self.prev_pos,
                        current_pos,
                        (255, 0, 255),
                        10
                    )

                self.prev_pos = current_pos

            # --------------------------------------
            # CLEAR CANVAS GESTURE
            # Thumb up, remaining fingers down
            # --------------------------------------

            elif fingers == [1, 0, 0, 0, 0]:

                self.canvas = np.zeros_like(img)
                self.prev_pos = None

                self.solve_latched = False

                with shared_state.lock:
                    shared_state.status = "Canvas cleared."
                    shared_state.answer = ""

            # --------------------------------------
            # SEND TO GEMINI
            # Four fingers up, thumb down
            # --------------------------------------

            elif fingers == [0, 1, 1, 1, 1]:

                self.prev_pos = None

                if not self.solve_latched:

                    self.solve_latched = True

                    if np.count_nonzero(self.canvas) == 0:

                        with shared_state.lock:
                            shared_state.status = "Draw something before submitting."

                    else:

                        with shared_state.lock:

                            if not shared_state.processing:

                                shared_state.processing = True
                                shared_state.status = "Gemini is solving your problem..."
                                shared_state.answer = ""

                                canvas_copy = self.canvas.copy()

                                thread = threading.Thread(
                                    target=solve_with_gemini,
                                    args=(canvas_copy, self.api_key),
                                    daemon=True
                                )

                                thread.start()

            else:

                self.prev_pos = None
                self.solve_latched = False

        else:

            self.prev_pos = None
            self.solve_latched = False

        # ------------------------------------------
        # COMBINE WEBCAM AND DRAWING CANVAS
        # ------------------------------------------

        combined = cv2.addWeighted(
            img,
            0.7,
            self.canvas,
            0.3,
            0
        )

        return av.VideoFrame.from_ndarray(
            combined,
            format="bgr24"
        )


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🧮 MATH WITH GESTURES USING AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    "### Draw mathematical problems using your fingers and let Gemini AI solve them!"
)


# --------------------------------------------------
# API KEY
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    api_key = st.text_input(
        "Enter your Gemini API Key",
        type="password",
        help="Your API key is kept in this Streamlit session."
    )

    st.markdown("---")

    st.subheader("Gesture Controls")

    st.write("☝️ Index finger: Draw")
    st.write("👍 Thumb only: Clear canvas")
    st.write("🖐️ Four fingers, thumb folded: Solve")


# --------------------------------------------------
# MAIN TWO-COLUMN LAYOUT
# --------------------------------------------------

left_col, right_col = st.columns(
    [1.2, 1],
    gap="large"
)


# --------------------------------------------------
# LEFT SIDE - WEBCAM
# --------------------------------------------------

with left_col:

    st.markdown(
        '<div class="section-title">📷 Live Webcam</div>',
        unsafe_allow_html=True
    )

    if api_key:

        webrtc_streamer(
            key="math-gesture-camera",
            video_processor_factory=lambda: GestureProcessor(api_key),
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True
        )

    else:

        st.info(
            "Enter your Gemini API key in the sidebar to start the application."
        )


# --------------------------------------------------
# RIGHT SIDE - ANSWER BOX
# --------------------------------------------------

with right_col:

    st.markdown(
        '<div class="section-title">💡 Answer</div>',
        unsafe_allow_html=True
    )

    @st.fragment(run_every="1s")
    def show_answer():

        with shared_state.lock:

            answer = shared_state.answer
            status = shared_state.status
            processing = shared_state.processing

        with st.container(border=True):

            if processing:

                st.info("⏳ Gemini is solving your problem...")

            elif answer:

                st.success("Solution generated!")

                st.markdown(answer)

            else:

                st.info(status)

                if not processing:
                    st.caption(
                        "Your mathematical solution will appear here."
                    )

    show_answer()


# --------------------------------------------------
# INSTRUCTIONS
# --------------------------------------------------

st.markdown("---")

st.subheader("How to Use")

st.markdown("""
<div class="instruction">

<b>Step 1:</b> Start the webcam and allow camera permission.<br><br>

<b>Step 2:</b> Raise your index finger and draw a mathematical problem.<br><br>

<b>Step 3:</b> Raise four fingers while keeping your thumb folded to submit the drawing.<br><br>

<b>Step 4:</b> Wait for Gemini AI to analyze the drawing and display the solution in the Answer section.<br><br>

<b>Step 5:</b> Raise only your thumb to clear the drawing and start again.

</div>
""", unsafe_allow_html=True)

st.caption(
    "Powered by Python | OpenCV | CV Zone | MediaPipe | Google Gemini | Streamlit"
)

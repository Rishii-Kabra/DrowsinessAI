import streamlit as st
from streamlit_webrtc import webrtc_streamer
import av  # PyAV handles the video frames
import cv2
import mediapipe as mp
import numpy as np
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import streamlit.components.v1 as components


def play_alarm_js():
    # This injects a small bit of JS to play a sound from a URL
    # You can use a public URL of a beep sound
    sound_url = "https://www.soundjay.com/buttons/beep-01a.mp3"
    components.html(
        f"""
        <audio autoplay>
          <source src="{sound_url}" type="audio/mp3">
        </audio>
        """,
        height=0,
    )

# --- UI SETTINGS ---
st.title("🛡️ FocusGuard AI Dashboard")
st.sidebar.title("Configuration")
# These sliders pass values into our logic
thresh = st.sidebar.slider("EAR Threshold", 0.15, 0.30, 0.21)
limit = st.sidebar.slider("Consecutive Frames", 5, 50, 20)


# --- THE LOGIC CLASS ---
class VideoProcessor:
    def __init__(self):
        # Initialize MediaPipe once when the app starts
        # New way: Gets the folder where your script is located
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'face_landmarker.task')

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.counter = 0  # Our Phase 2 Counter

    def recv(self, frame):
        # 1. Convert WebRTC frame to OpenCV (numpy)
        img = frame.to_ndarray(format="bgr24")

        # 2. Run MediaPipe Detection
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        timestamp = int(time.time() * 1000)
        result = self.detector.detect_for_video(mp_image, timestamp)

        if result.face_landmarks:
            # 3. EAR Calculation Logic
            lms = result.face_landmarks[0]

            # (Using our simplified EAR math from Phase 1)
            def get_dist(p1, p2):
                return np.linalg.norm(np.array([lms[p1].x, lms[p1].y]) - np.array([lms[p2].x, lms[p2].y]))

            ear = (get_dist(159, 145) / get_dist(33, 133) + get_dist(386, 374) / get_dist(362, 263)) / 2.0

            # 4. Phase 2: Drowsiness Logic
            if ear < thresh:
                self.counter += 1
            else:
                self.counter = 0

            # 5. UI Feedback Logic
            status = "!!! DROWSY !!!" if self.counter >= limit else "ACTIVE"
            color = (0, 0, 255) if status == "!!! DROWSY !!!" else (0, 255, 0)

            cv2.rectangle(img, (0, 0), (400, 60), (0, 0, 0), -1)  # Background for text
            cv2.putText(img, f"{status} | EAR: {ear:.2f}", (10, 40),
                        cv2.FONT_HERSHEY_DUPLEX, 1, color, 2, cv2.LINE_AA)

        # 6. Return the processed frame back to the browser
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# --- START THE STREAM ---
webrtc_streamer(key="focus-guard", video_processor_factory=VideoProcessor)
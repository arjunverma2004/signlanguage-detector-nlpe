import streamlit as st
import numpy as np
import av
import cv2
from gtts import gTTS
from PIL import Image
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# --- Page Configuration ---
st.set_page_config(
    page_title="Sign Language to Speech",
    page_icon="🤟",
    layout="centered",
    initial_sidebar_state="auto",
)

st.title("🤟 Sign Language to Speech 🔊")
st.write("This app translates American Sign Language (ASL) letters into speech.")
st.write("Enable your camera, show a sign, and see the translation!")

# --- Model and Labels Loading ---
# Use session state to load model only once
if 'model' not in st.session_state:
    try:
        st.session_state.model = load_model('keras_model.h5', compile=False)
        st.success("✅ Keras model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading Keras model: {e}")
        st.stop()

if 'class_names' not in st.session_state:
    try:
        with open('labels.txt', 'r') as f:
            st.session_state.class_names = [line.strip() for line in f.readlines()]
        st.success("✅ Class labels loaded successfully!")
    except FileNotFoundError:
        st.error("Error: labels.txt not found. Please ensure the file is in the same directory.")
        st.stop()

# --- Prediction and Audio State Management ---
if 'prediction' not in st.session_state:
    st.session_state.prediction = ""
if 'confidence' not in st.session_state:
    st.session_state.confidence = 0.0

# --- WebRTC Video Streamer ---
class SignLanguageTransformer(VideoTransformerBase):
    def __init__(self):
        self.model = st.session_state.model
        self.class_names = st.session_state.class_names

    def transform(self, frame: av.VideoFrame) -> np.ndarray:
        img = frame.to_ndarray(format="bgr24")
        
        # Preprocess the image to match model's input requirements
        # 1. Resize to 180x180
        processed_img = cv2.resize(img, (180, 180))
        
        # 2. Convert to RGB
        processed_img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        # 3. Normalize
        img_array = np.array(processed_img_rgb) / 255.0
        
        # 4. Expand dimensions for the model
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        prediction = self.model.predict(img_array)
        predicted_index = np.argmax(prediction)
        predicted_class = self.class_names[predicted_index]
        confidence = np.max(prediction) * 100

        # Update session state
        st.session_state.prediction = predicted_class
        st.session_state.confidence = confidence

        # Draw prediction on the frame
        cv2.putText(
            img,
            f"{predicted_class} ({confidence:.2f}%)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return img

# --- UI Layout ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Camera Feed")
    webrtc_ctx = webrtc_streamer(
        key="sign-language-detector",
        video_transformer_factory=SignLanguageTransformer,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )

with col2:
    st.subheader("Prediction")
    if webrtc_ctx.video_transformer:
        prediction_text = st.empty()
        confidence_text = st.empty()
        
        prediction_text.markdown(f"### Detected Sign: **{st.session_state.prediction}**")
        confidence_text.markdown(f"**Confidence**: `{st.session_state.confidence:.2f}%`")

        st.subheader("Text-to-Speech")
        if st.button("🔊 Play Audio", key="play_audio"):
            if st.session_state.prediction:
                try:
                    tts = gTTS(text=st.session_state.prediction, lang='en')
                    tts.save("prediction.mp3")
                    st.audio("prediction.mp3", format='audio/mp3', start_time=0)
                except Exception as e:
                    st.error(f"Could not generate audio: {e}")
            else:
                st.warning("No prediction yet to generate audio.")
    else:
        st.info("Click 'START' to enable the camera and begin prediction.")

st.sidebar.header("About")
st.sidebar.info(
    "This application uses a trained Keras model to recognize "
    "ASL letters from a live webcam feed and converts the detected letter to speech."
)
st.sidebar.header("Instructions")
st.sidebar.markdown(
    """
    1.  **Allow** camera access when prompted.
    2.  Click **START** to activate the camera.
    3.  Position your hand clearly in the frame to show an ASL letter.
    4.  The predicted letter will appear on the right.
    5.  Click the **Play Audio** button to hear the letter's name.
    """
)

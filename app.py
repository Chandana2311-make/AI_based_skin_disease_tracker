import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
import datetime

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AI Skin Disease Progress Tracker",
    page_icon="🩺",
    layout="centered"
)

# ---------- UI STYLE ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #fceabb, #f8b500);
}

h1, h2, h3 {
    color: #2c3e50;
    text-align: center;
}

.stButton>button {
    background-color: #2c3e50;
    color: white;
    border-radius: 10px;
    padding: 8px 16px;
}

.css-1d391kg {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("skin_model.h5")

model = load_model()

# ---------- CLASS LABELS ----------
classes = ["Benign", "Melanoma", "Nevus"]

# ---------- TITLE ----------
st.title("🩺 AI Skin Disease Progress Tracker")

st.markdown("""
### Upload sequential images of the same skin region to track progression over time.
""")

# ---------- FILE UPLOADER ----------
uploaded_file = st.file_uploader(
    "Upload Skin Image",
    type=["jpg", "jpeg", "png"]
)

# ---------- FUNCTION: IMAGE COMPARISON ----------
def compare_images(img1_path, img2_path):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    img1 = cv2.resize(img1, (224, 224))
    img2 = cv2.resize(img2, (224, 224))

    diff = cv2.absdiff(img1, img2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    change = np.sum(gray) / (224 * 224)

    return change

# ---------- MAIN PROCESS ----------
if uploaded_file is not None:

    # Read and resize image
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((224, 224))

    # Display uploaded image
    st.image(img, caption="Uploaded Image", width=250)

    # ---------- PREPROCESS ----------
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 224, 224, 3)

    # ---------- PREDICTION ----------
    pred = model.predict(img_array)

    result = classes[np.argmax(pred)]
    confidence = np.max(pred) * 100

    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: {confidence:.2f}%")

    # ---------- SAVE HISTORY ----------
    history_folder = "history"

    if not os.path.exists(history_folder):
        os.makedirs(history_folder)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = os.path.join(history_folder, f"img_{timestamp}.jpg")

    img.save(filename)

    # ---------- PROGRESS TRACKING ----------
    previous_image = "previous.jpg"

    if os.path.exists(previous_image):

        st.info("Comparing with previously uploaded image...")

        change = compare_images(previous_image, filename)

        if change < 5:
            status = "No significant change"
        elif change < 15:
            status = "Mild variation detected"
        elif change < 30:
            status = "Moderate change detected"
        else:
            status = "High progression detected"

        st.subheader("📊 Progress Analysis")

        st.write(f"Change Detected: {round(change, 2)}%")
        st.write(f"Status: {status}")

    else:
        st.info("First upload detected. Tracking will begin from the next upload.")

    # ---------- SAVE CURRENT IMAGE ----------
    img.save(previous_image)

    # ---------- MEDICAL MESSAGE ----------
    st.subheader("🩺 Medical Suggestion")

    if result == "Melanoma":
        st.error("⚠️ Potentially high-risk condition detected. Please consult a dermatologist immediately.")

    elif result == "Nevus":
        st.warning("Monitor this skin condition regularly for visible changes.")

    else:
        st.success("Condition appears less severe based on prediction.")

# ---------- IMAGE HISTORY TIMELINE ----------
if os.path.exists("history"):

    st.subheader("📅 Image History Timeline")

    image_files = sorted(os.listdir("history"))

    if len(image_files) > 0:

        cols = st.columns(3)

        for i, file in enumerate(image_files):

            path = os.path.join("history", file)

            with cols[i % 3]:
                st.image(
                    path,
                    caption=f"Day {i + 1}",
                    use_column_width=True
                )
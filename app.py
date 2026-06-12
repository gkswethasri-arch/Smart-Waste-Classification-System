import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("garbage_classifier.keras")

# Class names
classes = ['battery', 'biological', 'cardboard']

# Title
st.title("♻️ Smart Waste Classification System")

# Login
username = st.text_input("Username")
password = st.text_input("Password", type="password")

if username == "admin" and password == "1234":

    st.success("Login Successful ✅")

    # Upload image
    uploaded_file = st.file_uploader(
        "Upload Waste Image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        st.image(img, channels="BGR", caption="Uploaded Image")

        # Preprocess
        img_resized = cv2.resize(img, (224, 224))
        img_resized = img_resized.astype("float32") / 255.0
        img_resized = np.expand_dims(img_resized, axis=0)

        # Prediction
        prediction = model.predict(img_resized, verbose=0)

        predicted_class = classes[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        st.subheader("Prediction Result")

        st.write("Prediction Scores:", prediction)

        if confidence < 80:
            st.error("⚠️ Unknown Waste Type")
            st.write(f"Confidence: {confidence:.2f}%")

        else:
            st.success(f"Class: {predicted_class}")
            st.write(f"Confidence: {confidence:.2f}%")

            if predicted_class == "battery":
                st.warning("🔋 Hazardous Waste - Special Recycling Required")

            elif predicted_class == "biological":
                st.info("🌱 Organic Waste - Compostable")

            elif predicted_class == "cardboard":
                st.success("📦 Recyclable Waste")

else:
    st.info("Enter Username and Password")
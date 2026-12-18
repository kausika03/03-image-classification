import streamlit as st
from PIL import Image
from src.model import load_artifact, predict_image

st.set_page_config(page_title="Image Classification (PCA + SVM)", page_icon="🐾")
st.title("🐾 Cat vs. Dog Image Classification (PCA + SVM)")

artifact = load_artifact()
if artifact:
    st.success(f"Loaded trained artifact (`svm_pet_classifier.joblib`) — Demo Accuracy: {artifact['metrics']['accuracy']*100:.1f}%")
else:
    st.warning("Demo Mode: Training lightweight PCA+SVM pipeline on-the-fly.")

uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Image", width=250)
    label, conf = predict_image(img, artifact)
    st.metric("Prediction", f"{label} ({conf*100:.1f}% confidence)")

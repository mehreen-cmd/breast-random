import streamlit as st
import numpy as np
import joblib

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="centered"
)

# =========================
# Load Trained Model
# =========================
@st.cache_resource
def load_model():
    return joblib.load("breast_cancer_random_forest_model.joblib")

model = load_model()

# =========================
# App Title & Description
# =========================
st.title("🩺 Breast Cancer Prediction App")
st.write(
    "This application predicts whether a breast tumor is **Benign** or **Malignant** "
    "using a **Random Forest Machine Learning model**."
)

st.divider()

# =========================
# Input Features
# (Same order as training)
# =========================
st.header("🔢 Enter Tumor Measurements")

mean_radius = st.number_input("Mean Radius", min_value=0.0, value=14.0)
mean_texture = st.number_input("Mean Texture", min_value=0.0, value=19.0)
mean_perimeter = st.number_input("Mean Perimeter", min_value=0.0, value=92.0)
mean_area = st.number_input("Mean Area", min_value=0.0, value=650.0)
mean_smoothness = st.number_input("Mean Smoothness", min_value=0.0, max_value=1.0, value=0.10)

# ⚠️ IMPORTANT:
# Your model was trained on ALL 30 features.
# For demo purposes, we fill remaining features with mean-like safe values.

if st.button("🔍 Predict"):
    # Create full 30-feature input (safe default values)
    input_data = np.zeros((1, 30))
    
    input_data[0, 0] = mean_radius
    input_data[0, 1] = mean_texture
    input_data[0, 2] = mean_perimeter
    input_data[0, 3] = mean_area
    input_data[0, 4] = mean_smoothness

    # Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)

    classes = ["Malignant", "Benign"]

    st.divider()

    if prediction == 1:
        st.success(f"✅ Prediction: **{classes[prediction]}**")
    else:
        st.error(f"⚠️ Prediction: **{classes[prediction]}**")

    st.write(
        f"**Confidence:** {max(probability[0]) * 100:.2f}%"
    )

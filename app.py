
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load('diabetes_logistic_model.pkl')

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")

st.write(
    "Enter the required information to get a model prediction."
)

st.info(
    "This is an educational machine learning project, "
    "not a medical diagnosis."
)

# User inputs
pregnancies = st.number_input(
    "Pregnancies",
    min_value=0,
    max_value=20,
    value=0
)

glucose = st.number_input(
    "Glucose",
    min_value=0.0,
    max_value=300.0,
    value=120.0
)

blood_pressure = st.number_input(
    "Blood Pressure",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

skin_thickness = st.number_input(
    "Skin Thickness",
    min_value=0.0,
    max_value=100.0,
    value=20.0
)

insulin = st.number_input(
    "Insulin",
    min_value=0.0,
    max_value=900.0,
    value=80.0
)

bmi = st.number_input(
    "BMI",
    min_value=0.0,
    max_value=80.0,
    value=25.0
)

dpf = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

# Prediction
if st.button("Predict Diabetes"):

    input_data = pd.DataFrame({
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [blood_pressure],
        'SkinThickness': [skin_thickness],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [dpf],
        'Age': [age]
    })

    # Apply the same zero-value handling
    zero_columns = [
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI'
    ]

    input_data[zero_columns] = (
        input_data[zero_columns].replace(0, np.nan)
    )

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Model-estimated probability of Outcome = 1",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.warning(
            "The model predicts Outcome = 1."
        )
    else:
        st.success(
            "The model predicts Outcome = 0."
        )

    st.caption(
        "This prediction is not a diagnosis. "
        "Consult a qualified healthcare professional "
        "for medical interpretation."
    )

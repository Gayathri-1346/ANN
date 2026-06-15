import streamlit as st
import pandas as pd
import pickle
import tensorflow as tf

# Load Model
model = tf.keras.models.load_model("loan_ann_model.keras")

# Load Scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction Using ANN")

st.write("Enter applicant details below")

# Inputs

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

married = st.selectbox(
    "Married",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0.0,
    value=120.0
)

loan_term = st.number_input(
    "Loan Amount Term",
    min_value=0.0,
    value=360.0
)

credit_history = st.selectbox(
    "Credit History",
    [0.0, 1.0]
)

property_area = st.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0.0,
    value=5000.0
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0.0,
    value=0.0
)

if st.button("Predict Loan Status"):

    # Manual Encoding

    gender = 1 if gender == "Male" else 0

    married = 1 if married == "Yes" else 0

    education = 0 if education == "Graduate" else 1

    self_employed = 1 if self_employed == "Yes" else 0

    dependents_map = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3+": 3
    }

    property_map = {
        "Rural": 0,
        "Semiurban": 1,
        "Urban": 2
    }

    dependents = dependents_map[dependents]
    property_area = property_map[property_area]

    total_income = (
        applicant_income +
        coapplicant_income
    )

    input_data = pd.DataFrame([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        loan_amount,
        loan_term,
        credit_history,
        property_area,
        total_income
    ]],
    columns=[
        'Gender',
        'Married',
        'Dependents',
        'Education',
        'Self_Employed',
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History',
        'Property_Area',
        'TotalIncome'
    ])

    # Scale Input

    input_scaled = scaler.transform(input_data)

    # Predict

    prediction = model.predict(input_scaled)

    probability = prediction[0][0]

    if probability >= 0.5:
        st.success(
            f"✅ Loan Approved ({probability:.2%})"
        )
    else:
        st.error(
            f"❌ Loan Rejected ({(1 - probability):.2%})"
        )


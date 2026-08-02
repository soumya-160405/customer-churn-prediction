import streamlit as st
import pandas as pd
import joblib

#Loading the trained churn model

model = joblib.load("churn_model.pkl")

# Load feature names used during training
model_features = model.feature_names_in_


st.title("Customer Churn Prediction App")
st.write("Fill in the customer details to predict churn risk.")

st.subheader("Customer Information")

gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Has Partner?", ["Yes", "No"])
Dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=1)
MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=50.0)

PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

InternetService = st.selectbox(
    "Internet Service", ["DSL", "Fiber optic", "No"]
)

OnlineSecurity = st.selectbox(
    "Online Security", ["Yes", "No", "No internet service"]
)
OnlineBackup = st.selectbox(
    "Online Backup", ["Yes", "No", "No internet service"]
)
DeviceProtection = st.selectbox(
    "Device Protection", ["Yes", "No", "No internet service"]
)
TechSupport = st.selectbox(
    "Tech Support", ["Yes", "No", "No internet service"]
)
StreamingTV = st.selectbox(
    "Streaming TV", ["Yes", "No", "No internet service"]
)
StreamingMovies = st.selectbox(
    "Streaming Movies", ["Yes", "No", "No internet service"]
)

Contract = st.selectbox(
    "Contract Type", ["Month-to-month", "One year", "Two year"]
)
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

input_data = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [SeniorCitizen],
    "Partner": [Partner],
    "Dependents": [Dependents],
    "tenure": [tenure],
    "PhoneService": [PhoneService],
    "MultipleLines": [MultipleLines],
    "InternetService": [InternetService],
    "OnlineSecurity": [OnlineSecurity],
    "OnlineBackup": [OnlineBackup],
    "DeviceProtection": [DeviceProtection],
    "TechSupport": [TechSupport],
    "StreamingTV": [StreamingTV],
    "StreamingMovies": [StreamingMovies],
    "Contract": [Contract],
    "PaperlessBilling": [PaperlessBilling],
    "PaymentMethod": [PaymentMethod],
    "MonthlyCharges": [MonthlyCharges],
    "TotalCharges": [TotalCharges]
})

# --- Prediction Section ---
if st.button("Predict Churn"):
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"⚠️ Customer is likely to churn (Probability: {probability:.2f})")
        else:
            st.success(f"✅ Customer is unlikely to churn (Probability: {probability:.2f})")

        st.progress(int(probability * 100))

    except Exception as e:
        st.error(f"Prediction failed: {e}")

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load saved model files
model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# Page title
st.title("⚡ EB Bill Prediction Dashboard")

# User inputs
month = st.number_input("Month", min_value=1, max_value=12, value=5)
year = st.number_input("Year", min_value=2023, max_value=2035, value=2026)

season = st.selectbox("Season", label_encoders["Season"].classes_)
region = st.selectbox("Region", label_encoders["Region"].classes_)
connection = st.selectbox("Connection Type", label_encoders["Connection_Type"].classes_)

units = st.number_input("Units Consumed", min_value=0.0, value=300.0)
temperature = st.number_input("Temperature", min_value=0.0, value=35.0)
tariff = st.number_input("Tariff per Unit", min_value=0.0, value=6.0)
fixed = st.number_input("Fixed Charges", min_value=0.0, value=100.0)

# Prediction
if st.button("Predict EB Bill"):
    input_df = pd.DataFrame([{
        "Month": month,
        "Year": year,
        "Season": label_encoders["Season"].transform([season])[0],
        "Region": label_encoders["Region"].transform([region])[0],
        "Connection_Type": label_encoders["Connection_Type"].transform([connection])[0],
        "Units_Consumed": units,
        "Temperature": temperature,
        "Tariff_per_Unit": tariff,
        "Fixed_Charges": fixed
    }])

    input_scaled = scaler.transform(input_df)
    input_pca = pca.transform(input_scaled)

    prediction = model.predict(input_pca)[0]

    st.success(f"Predicted EB Bill: ₹ {prediction:.2f}")

    labels = ["Units Cost", "Fixed Charges"]
    values = [units * tariff, fixed]

    fig, ax = plt.subplots()
    ax.pie(values, labels=labels, autopct="%1.1f%%")
    ax.set_title("Bill Component Distribution")
    st.pyplot(fig)
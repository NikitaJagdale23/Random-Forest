import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import warnings

# ---------------- Load Model ----------------
model = joblib.load("model.joblib")
preprocessor = joblib.load("preprocessor.joblib")

st.set_page_config(page_title="Travel Prediction App")

st.title("✈️ Travel Package Prediction")

# ---------------- User Inputs ----------------

Age = st.number_input("Age", 18, 100, 30)
TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
CityTier = st.selectbox("City Tier", [1, 2, 3])
DurationOfPitch = st.number_input("Duration Of Pitch", 1, 100, 10)
Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
Gender = st.selectbox("Gender", ["Male", "Female"])
NumberOfFollowups = st.number_input("Number Of Followups", 0, 10, 2)
ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
PreferredPropertyStar = st.selectbox("Preferred Property Star", [3, 4, 5])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
NumberOfTrips = st.number_input("Number Of Trips", 0, 20, 1)
Passport = st.selectbox("Passport", [0, 1])
PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)
OwnCar = st.selectbox("Own Car", [0, 1])
Designation = st.selectbox("Designation", ["Manager", "Executive", "Senior Manager", "AVP", "VP"])
MonthlyIncome = st.number_input("Monthly Income", 1000, 1000000, 30000)
TotalVisiting = st.number_input("Total Visiting", 0, 20, 1)

# ---------------- Prediction ----------------

if st.button("Predict"):

    input_df = pd.DataFrame({
        'Age': [Age],
        'TypeofContact': [TypeofContact],
        'CityTier': [CityTier],
        'DurationOfPitch': [DurationOfPitch],
        'Occupation': [Occupation],
        'Gender': [Gender],
        'NumberOfFollowups': [NumberOfFollowups],
        'ProductPitched': [ProductPitched],
        'PreferredPropertyStar': [PreferredPropertyStar],
        'MaritalStatus': [MaritalStatus],
        'NumberOfTrips': [NumberOfTrips],
        'Passport': [Passport],
        'PitchSatisfactionScore': [PitchSatisfactionScore],
        'OwnCar': [OwnCar],
        'Designation': [Designation],
        'MonthlyIncome': [MonthlyIncome],
        'TotalVisiting': [TotalVisiting]
    })

    transformed_data = preprocessor.transform(input_df)

    prediction = model.predict(transformed_data)[0]
    probability = model.predict_proba(transformed_data)[0][1]

    if prediction == 1:
        st.success(f"Customer will buy package ✅")
    else:
        st.error(f"Customer will NOT buy package ❌")

    st.write(f"Probability: {probability:.2f}")

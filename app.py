import streamlit as st
import pickle
import numpy as np

with open("random_model.sav", "rb") as f:
    model = pickle.load(f)

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write("Enter booking details to predict whether the booking will be **Cancelled (1)** or **Not Cancelled (0)**.")


lead_time = st.number_input("Lead Time (days before booking)", min_value=0, value=30)
avg_price = st.number_input("Average Price", min_value=0.0, value=100.0, step=1.0)
special_requests = st.number_input("Special Requests", min_value=0, value=0, step=1)
repeated = st.selectbox("Repeated Guest?", [0, 1])
p_c = st.number_input("P-C", min_value=0, value=1, step=1)
p_not_c = st.number_input("P-not-C", min_value=0, value=1, step=1)
car_parking = st.selectbox("Car Parking Space?", [0, 1])
num_adults = st.number_input("Number of Adults", min_value=0, value=2, step=1)
number_of_children =  st.number_input("Number of Children", min_value=0, value=2, step=1)

features = np.array([[lead_time, avg_price, special_requests, repeated, p_c, p_not_c, car_parking, num_adults,number_of_children]])


if st.button("Predict Booking Status"):
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0] 
    
    if prediction == 1:
        st.error(f"❌ Booking will be **Cancelled**")
    else:
        st.success(f"✅ Booking will be **Not Cancelled**")
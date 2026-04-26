import streamlit as st
import pickle
import pandas as pd

model, scaler = pickle.load(open('model.pkl','rb'))

st.title("Customer Segmentation")

age = st.number_input("Age", value=30)
annual_income = st.number_input("Annual Income", value=50000)
purchase_amount = st.number_input("Purchase Amount", value=200)
loyalty_score = st.number_input("Loyalty Score", value=50)
purchase_frequency = st.number_input("Purchase Frequency", value=5)

region = st.selectbox("Region", ["North","South","West"])

region_North = 1 if region=="North" else 0
region_South = 1 if region=="South" else 0
region_West = 1 if region=="West" else 0

input_df = pd.DataFrame([[
    age,
    annual_income,
    purchase_amount,
    loyalty_score,
    purchase_frequency,
    region_North,
    region_South,
    region_West
]], columns=[
    'age',
    'annual_income',
    'purchase_amount',
    'loyalty_score',
    'purchase_frequency',
    'region_North',
    'region_South',
    'region_West'
])

if st.button("Predict Cluster"):
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
cluster_names = {
    0: "Low Value Customer",
    1: "Medium Value Customer",
    2: "High Value Customer"
}

st.success(cluster_names[pred])
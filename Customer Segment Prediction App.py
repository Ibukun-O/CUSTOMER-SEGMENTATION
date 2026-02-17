# -*- coding: utf-8 -*-
"""
Created on Sun Feb 15 17:54:00 2026

@author: USER
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib

kmeans = joblib.load(open('C:/Users/USER/Documents/k-means model.pkl', 'rb'))
scaler = joblib.load(open("C:/Users/USER/Documents/scaler.pkl", 'rb'))


st.title("Customer Segmentation App")
st.write("Enter Customer Details To Predict Their Segment")


age = st.number_input("Age of customer", min_value=18, max_value= 100, value=35)
income = st.number_input("Total Income", min_value=0, max_value=200000, value=5000)
total_spending = st.number_input("Total_spending (Sum of purchases)", min_value=0,
                                 max_value=5000, value=1000)
num_web_purchases = st.number_input("Number of web purchases", min_value=0,
                                    max_value=100, value=3)
num_store_purchases = st.number_input("Number of store purchases", min_value=0,
                                      max_value=100, value=5)
num_web_visits = st.number_input("Number of web visits", min_value=0, max_value=50,
                                 value=3)
recency = st.number_input("Days since last purchase", min_value=0, max_value=365,
                          value=30)


input_data = pd.DataFrame({
    "Age" : [age],
    "Income" : [income],
    "Total_Spending": [total_spending],
    "NumWebPurchases": [num_web_purchases],
    "NumStorePurchases": [num_store_purchases],
    "NumWebVisitMonth": [num_web_visits],
    "Recency": [recency]
})

input_scaled = scaler.transform(input_data)

if st.button("Predict Segment"):
    cluster = kmeans.predict(input_scaled)[0]
    
    st.success(f"Predicted Segment: Cluster {cluster}")
    
    





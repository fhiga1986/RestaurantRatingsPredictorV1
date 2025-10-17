import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

scaler = joblib.load('Scaler.pkl')

st.title("Restaurant Ratings Predictor App")

st.set_page_config(layout="wide")

st.caption("This app helps you to predict a restaurant revies class")

st.divider()

averagecost = st.number_input("Enter estimated average cost for two", min_value=50, max_value=999999, value=1000,
                              step=200)

tablebooking = st.selectbox("Restaurant has table booking?", ["Yes", "No"])

onlinedelivery = st.selectbox("Restaurant has online delivery?", ["Yes", "No"])

pricerange = st.selectbox("What is the price range (1 Cheapest, 4 Most Expensive)", [1, 2, 3, 4])

predictbutton = st.button("Predict the review!")

st.divider()

model = joblib.load("mlmodel.pkl")

bookingstatus = 1 if tablebooking == "Yes" else 0

deliverystatus = 1 if onlinedelivery == "Yes" else 0

values = [[averagecost, bookingstatus, deliverystatus, pricerange]]
my_X_values = np.array(values)

X = scaler.transform(my_X_values)

# Has Table booking 0 is No
# Has Table booking 1 is Yes
# Has Online Delivery 0 is No
# Has Online Delivery 1 is Yes

# averagecost = scaler.fit_transform(averagecost)
# bookingstatus = scaler.fit_transform(averagecost)
# deliverystatus = scaler.fit_transform(averagecost)
# pricerange = scaler.fit_transform(pricerange)

if predictbutton:
    st.snow()

    prediction = model.predict(X)

    st.write(prediction)

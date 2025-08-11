import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_wine



# Load model and scaler
model = joblib.load('logistic_regression_model.pkl')
scaler = joblib.load('wine.pkl')

wine = load_wine()
feature_names = ['alcohol','malic_acid','ash','alcalinity_of_ash','magnesium',
                 'total_phenols','flavanoids','nonflavanoid_phenols','proanthocyanins',
                 'color_intensity','hue','od280/od315_of_diluted_wines','proline']
wine_classes = wine.target_names

st.title("Wine Classifier")

# Collect input features from user
inputs = {}
for feat in feature_names:
    inputs[feat] = st.number_input(f"Enter {feat.replace('_', ' ').title()}", format="%.6f")

if st.button("Predict"):
    try:
        # Convert inputs to DataFrame
        input_df = pd.DataFrame([inputs])

        # Scale input
        input_scaled = scaler.transform(input_df)

        # Predict class and probabilities
        pred_class = model.predict(input_scaled)[0]
        pred_proba = model.predict_proba(input_scaled)[0]

        st.write(f"### Predicted wine class: {wine_classes[pred_class]} (class {pred_class})")

        st.write("### Prediction probabilities:")
        for i, class_name in enumerate(wine_classes):
            st.write(f"{class_name}: {pred_proba[i]*100:.2f}%")
    except Exception as e:
        st.error(f"Error: {e}")

import streamlit as st
import pandas as pd
import pickle

@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as model_file:
        model = pickle.load(model_file)

    with open("feature_cols.pkl", "rb") as columns_file:
        model_columns = pickle.load(columns_file)

    with open("label_encoders.pkl", "rb") as encoders_file:
        label_encoders = pickle.load(encoders_file)

    return model, model_columns, label_encoders


model, model_columns, label_encoders = load_artifacts()

st.title("House Price Prediction System")

st.write("Enter Property Details")

input_data = {}

for col in model_columns:
    if col in label_encoders:
        selected_value = st.selectbox(col, label_encoders[col].classes_)
        input_data[col] = label_encoders[col].transform([selected_value])[0]
    else:
        input_data[col] = st.number_input(col, value=0.0)

input_df = pd.DataFrame([input_data])

if st.button("Predict Price"):

    prediction = model.predict(input_df)

    st.success(f"Predicted Price: {prediction[0]}")

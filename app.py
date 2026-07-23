import joblib
import pandas as pd
import streamlit as st

loaded_model = joblib.load("Model/loan_model.pkl")
loaded_scaler = joblib.load("Model/scaler (5).pkl")
loaded_columns = joblib.load("Model/columns (3).pkl")

st.set_page_config(
    page_title = "Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Approval Prediction")
st.write("Enter the applicant details")

dependents = st.number_input(
    "Number of Dependents",
    min_value=0,
    max_value=10,
    value=1
)

income = st.number_input(
    "Annual Income",
    min_value=0,
    value=5000000
)

loan_amount= st.number_input(
    "Loan Amount",
    min_value=0,
    value=10000000
)

loan_term = st.number_input(
    "Loan Term",
    min_value=1,
    value=12
)

cibil = st.number_input(
    "CIBIL Score",
    min_value=300,
    max_value=900,
    value=700
)

residential = st.number_input(
    "Residential Assets Value",
    min_value=0,
    value=5000000
)

commercial = st.number_input(
    "Commercial Assetes Value",
    min_value=0,
    value=2000000
)

luxury = st.number_input(
    "Luxury Assets Value",
    min_value=0,
    value=8000000
)

bank = st.number_input(
    "Bank Asset Value",
    min_value=0,
    value=3000000
)

education = st.selectbox(
    "Education",
    [
        "Graduate", "Not Graduate"
    ]
)

self_emp = st.selectbox(
    "Self Employed",
    [
        "No",
        "Yes"
    ]
)

if st.button("Predict"):
    input_data = {
        "no_of_dependents" : dependents,
        "income_annum" : income,
        "loan_amount" : loan_amount,
        "loan_term" : loan_term,
        "cibil_score" : cibil,
        "residential_assets_value" : residential,
        "commercial_assets_value" : commercial,
        "luxury_assets_value" : luxury,
        "bank_assest_value" : bank,

        "education_ Not Graduate" : education == "Not Graduate",
        "self_employed_ Yes" : self_emp == "Yes"
    }

    input_df = pd.DataFrame([input_data])

    input_df = input_df.reindex(columns=loaded_columns, fill_value=0)

    numeric_cols = [
        "no_of_dependents",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value"
    ]

    input_df[numeric_cols] = loaded_scaler.transform(
        input_df[numeric_cols]
    )

    prediction = loaded_model.predict(input_df)
    if prediction[0] == 1:
        st.success("Loan Approval")
    else:
        st.error("Loan Rejected")
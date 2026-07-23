import joblib
import pandas as pd

loaded_model = joblib.load("Model/loan_model.pkl")
loaded_scaler = joblib.load("Model/scaler (5).pkl")
loaded_columns = joblib.load("Model/columns (3).pkl")

sample = {
    "no_of_dependents" : 2,
    "income_annum" : 5000000,
    "loan_amount" : 15000000,
    "loan_term" : 12,
    "cibil_score" : 750,
    "residential_assets_value" : 8000000,
    "commercial_assets_value" : 3000000,
    "luxury_assets_value" : 12000000,
    "bank_asset_value" : 4000000,
    "education_ Not Graduate": False,
    "self_employed_ Yes": True

  
}

sample_df = pd.DataFrame([sample])
sample_df = sample_df.reindex(columns=loaded_columns, fill_value=0)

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

sample_df[numeric_cols] = loaded_scaler.transform(sample_df[numeric_cols])

prediction = loaded_model.predict(sample_df)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")

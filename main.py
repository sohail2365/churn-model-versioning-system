from fastapi import FastAPI
import joblib
import json
from pydantic import BaseModel
import pandas as pd
import random
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Load model versions
models = {
    "v1": joblib.load("churn_model_v1.pkl"),
    "v2": joblib.load("churn_model_v2.pkl"),
    "v3": joblib.load("churn_model_v3.pkl"),
}

std_scaler = joblib.load('std_scaler.pkl')
robust_scaler = joblib.load('robust_scaler_churn.pkl')

with open("model_versions_metadata.json") as f:
    metadata = json.load(f)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)    
    
active_version = "v1"

class VersionSwitch(BaseModel):
    version: str
    
class CustomerInput(BaseModel):
    gender: str  # "Male" or "Female"
    SeniorCitizen: int  # 0 or 1
    Partner: str  # "Yes" or "No"
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    PaperlessBilling: str
    MonthlyCharges: float
    TotalCharges: float
    InternetService: str  # "DSL", "Fiber optic", "No"
    Contract: str  # "Month-to-month", "One year", "Two year"
    PaymentMethod: str  # "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"    

# Track karne ke liye counters
ab_stats = {
    "v1": {"count": 0, "predictions_yes": 0},
    "v3": {"count": 0, "predictions_yes": 0}
}

def preprocess_customer(customer: CustomerInput):
    data = customer.dict()
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
                   'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                   'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in binary_cols:
        data[col] = 1 if data[col] == 'Yes' else 0
    data['gender'] = 1 if data['gender'] == 'Female' else 0
    
    df_input = pd.DataFrame([data])
    df_input = pd.get_dummies(df_input, columns=['InternetService', 'Contract', 'PaymentMethod'])
    
    expected_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService',
                      'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                      'StreamingTV', 'StreamingMovies', 'PaperlessBilling', 'MonthlyCharges', 'TotalCharges',
                      'InternetService_Fiber optic', 'InternetService_No', 'Contract_One year', 'Contract_Two year',
                      'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check']
    for col in expected_cols:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[expected_cols]
    
    df_input[['tenure', 'MonthlyCharges']] = std_scaler.transform(df_input[['tenure', 'MonthlyCharges']])
    df_input[['TotalCharges']] = robust_scaler.transform(df_input[['TotalCharges']])
    
    return df_input
@app.get("/")
def check_health():
    return{"current_status": "Server is running.", "active_version": active_version} 



@app.get("/versions")
def list_versions():
    return {
        "active_version": active_version,
        "available_versions": metadata
    }


@app.post("/set-active-version")
def set_active_version(switch: VersionSwitch):
    global active_version
    if switch.version not in models:
        return {"error": f"Version '{switch.version}' not found. Available: {list(models.keys())}"}
    active_version = switch.version
    return {"message": "Active version updated", "active_version": active_version}   

@app.post("/predict")
def predict(customer: CustomerInput):
   df_input = preprocess_customer(customer)
   model = models[active_version]
   prediction = model.predict(df_input)[0]
   probability = model.predict_proba(df_input)[0][1]
   return{
       "model_used": active_version,
       "churn_pred": "Yes" if prediction == 1 else "No",
       "churn_probability": round(float(probability),3)
   }
@app.post("/predict-ab")
def predict_ab(customer: CustomerInput):
    chosen_version = random.choice(["v1", "v3"])
    df_input = preprocess_customer(customer)
    model = models[chosen_version]
    prediction = model.predict(df_input)[0]
    
    ab_stats[chosen_version]["count"] += 1
    if prediction == 1:
        ab_stats[chosen_version]["predictions_yes"] += 1
    
    return {
        "model_used": chosen_version,
        "churn_prediction": "Yes" if prediction == 1 else "No"
    }

@app.get("/ab-stats")
def get_ab_stats():
    return ab_stats
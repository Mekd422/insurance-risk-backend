from fastapi import FastAPI
from pathlib import Path
import joblib
import pandas as pd

from app.schemas import InsuranceInput
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="Insurance Risk Prediction API",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


BASE_DIR = Path(__file__).resolve().parent

lr_model = joblib.load(
    BASE_DIR / "ml_models/logistic_regression_pipeline.joblib"
)

dt_model = joblib.load(
    BASE_DIR / "ml_models/decision_tree_pipeline.joblib"
)

@app.get("/")
def root():
    return {"status": "API is running"}

@app.post("/predict")
def predict_risk(data: InsuranceInput):

    # ✅ CREATE DATAFRAME WITH CORRECT COLUMN NAMES
    input_df = pd.DataFrame([{
        "VehicleType": data.VehicleType,
        "RegistrationYear": data.RegistrationYear,
        "cubiccapacity": data.cubiccapacity,
        "kilowatts": data.kilowatts,
        "NumberOfDoors": data.NumberOfDoors,
        "Gender": data.Gender,
        "MaritalStatus": data.MaritalStatus,
        "Province": data.Province,
        "SumInsured": data.SumInsured
    }])

    lr_pred = int(lr_model.predict(input_df)[0])
    dt_pred = int(dt_model.predict(input_df)[0])
    lr_prob = lr_model.predict_proba(input_df)[0][1]


    return {
        "logistic_regression": lr_pred,
        "logistic_probability": round(float(lr_prob), 3),
        "decision_tree": dt_pred
    }

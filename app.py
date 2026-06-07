import sys
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from insurance.pipeline.prediction_pipeline import PredictionPipeline
from insurance.pipeline.training_pipeline import TrainingPipeline
from insurance.exception import InsuranceException
from insurance.logger import logging


app = FastAPI(
    title="Insurance Premium Prediction API",
    description="FastAPI app for predicting medical insurance charges using an MLOps pipeline.",
    version="1.0.0",
)


class InsuranceInput(BaseModel):
    age: int = Field(..., ge=1, le=100, example=29)
    sex: str = Field(..., example="female")
    bmi: float = Field(..., ge=1, le=100, example=27.5)
    children: int = Field(..., ge=0, le=10, example=1)
    smoker: str = Field(..., example="no")
    region: str = Field(..., example="southeast")


@app.get("/")
def home():
    return {
        "message": "Insurance Premium Prediction API is running successfully."
    }


@app.post("/predict")
def predict_insurance_premium(input_data: InsuranceInput):
    try:
        logging.info("Prediction request received.")

        data = input_data.model_dump()

        input_df = pd.DataFrame([data])

        prediction_pipeline = PredictionPipeline()
        prediction = prediction_pipeline.predict(input_df)

        predicted_value = round(float(prediction[0]), 2)

        logging.info(f"Prediction completed: {predicted_value}")

        return {
            "input": data,
            "predicted_insurance_charges": predicted_value,
        }

    except Exception as e:
        raise InsuranceException(e, sys)


@app.get("/training")
def run_training_pipeline():
    try:
        logging.info("Training pipeline triggered from FastAPI.")

        training_pipeline = TrainingPipeline()
        model_pusher_artifact = training_pipeline.run_pipeline()

        return {
            "message": "Training pipeline completed successfully.",
            "saved_model_path": model_pusher_artifact.saved_model_path,
            "pushed_model_path": model_pusher_artifact.pushed_model_path,
        }

    except Exception as e:
        raise InsuranceException(e, sys)
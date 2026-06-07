import os
import sys
import pandas as pd

from insurance.constants import SAVED_MODEL_DIR, MODEL_TRAINER_TRAINED_MODEL_NAME
from insurance.exception import InsuranceException
from insurance.utils.main_utils import load_object


class CustomData:
    def __init__(
        self,
        age: int,
        sex: str,
        bmi: float,
        children: int,
        smoker: str,
        region: str,
    ):
        self.age = age
        self.sex = sex
        self.bmi = bmi
        self.children = children
        self.smoker = smoker
        self.region = region

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            custom_data_input_dict = {
                "age": [self.age],
                "sex": [self.sex],
                "bmi": [self.bmi],
                "children": [self.children],
                "smoker": [self.smoker],
                "region": [self.region],
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise InsuranceException(e, sys)


class PredictionPipeline:
    def __init__(self):
        pass

    def predict(self, input_dataframe: pd.DataFrame):
        try:
            model_path = os.path.join(
                SAVED_MODEL_DIR,
                MODEL_TRAINER_TRAINED_MODEL_NAME,
            )

            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Model file not found at {model_path}. "
                    f"Please run training pipeline first."
                )

            model = load_object(model_path)

            prediction = model.predict(input_dataframe)

            return prediction

        except Exception as e:
            raise InsuranceException(e, sys)
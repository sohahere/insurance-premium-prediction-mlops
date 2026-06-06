import sys
import pandas as pd

from insurance.exception import InsuranceException


class InsuranceModel:
    def __init__(self, preprocessing_object, trained_model_object):
        try:
            self.preprocessing_object = preprocessing_object
            self.trained_model_object = trained_model_object

        except Exception as e:
            raise InsuranceException(e, sys)

    @staticmethod
    def create_engineered_features(dataframe: pd.DataFrame) -> pd.DataFrame:
        try:
            dataframe = dataframe.copy()

            dataframe["bmi_category"] = pd.cut(
                dataframe["bmi"],
                bins=[0, 18.5, 24.9, 29.9, 100],
                labels=["underweight", "normal", "overweight", "obese"],
            )

            dataframe["age_group"] = pd.cut(
                dataframe["age"],
                bins=[0, 25, 35, 45, 55, 100],
                labels=["young", "adult", "middle_aged", "senior", "elder"],
            )

            dataframe["is_obese"] = (dataframe["bmi"] >= 30).astype(int)

            dataframe["smoker_obese_interaction"] = (
                (dataframe["smoker"] == "yes") & (dataframe["is_obese"] == 1)
            ).astype(int)

            dataframe["bmi_category"] = dataframe["bmi_category"].astype(str)
            dataframe["age_group"] = dataframe["age_group"].astype(str)

            return dataframe

        except Exception as e:
            raise InsuranceException(e, sys)

    def predict(self, dataframe):
        try:
            dataframe = self.create_engineered_features(dataframe)

            transformed_features = self.preprocessing_object.transform(dataframe)

            prediction = self.trained_model_object.predict(transformed_features)

            return prediction

        except Exception as e:
            raise InsuranceException(e, sys)
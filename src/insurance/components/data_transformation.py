import os
import sys
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from insurance.constants import TARGET_COLUMN
from insurance.entity.config_entity import DataTransformationConfig
from insurance.entity.artifact_entity import (
    DataValidationArtifact,
    DataTransformationArtifact,
)
from insurance.exception import InsuranceException
from insurance.logger import logging
from insurance.utils.main_utils import save_object


class DataTransformation:
    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config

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

    def get_data_transformer_object(self) -> ColumnTransformer:
        try:
            numerical_columns = [
                "age",
                "bmi",
                "children",
                "is_obese",
                "smoker_obese_interaction",
            ]

            categorical_columns = [
                "sex",
                "smoker",
                "region",
                "bmi_category",
                "age_group",
            ]

            numerical_pipeline = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                ]
            )

            categorical_pipeline = Pipeline(
                steps=[
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("numerical_pipeline", numerical_pipeline, numerical_columns),
                    ("categorical_pipeline", categorical_pipeline, categorical_columns),
                ]
            )

            logging.info("Preprocessing object created successfully.")

            return preprocessor

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            logging.info("Data transformation started.")

            if not self.data_validation_artifact.validation_status:
                raise Exception("Data validation failed. Cannot start transformation.")

            train_df = pd.read_csv(self.data_validation_artifact.valid_train_file_path)
            test_df = pd.read_csv(self.data_validation_artifact.valid_test_file_path)

            logging.info(f"Train dataframe shape before duplicate removal: {train_df.shape}")
            logging.info(f"Test dataframe shape before duplicate removal: {test_df.shape}")

            train_df.drop_duplicates(inplace=True)
            test_df.drop_duplicates(inplace=True)

            logging.info(f"Train dataframe shape after duplicate removal: {train_df.shape}")
            logging.info(f"Test dataframe shape after duplicate removal: {test_df.shape}")

            train_df = self.create_engineered_features(train_df)
            test_df = self.create_engineered_features(test_df)

            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN], axis=1)
            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN], axis=1)
            target_feature_test_df = test_df[TARGET_COLUMN]

            preprocessor = self.get_data_transformer_object()

            transformed_input_train_feature = preprocessor.fit_transform(
                input_feature_train_df
            )

            transformed_input_test_feature = preprocessor.transform(
                input_feature_test_df
            )

            train_arr = np.c_[
                transformed_input_train_feature,
                np.array(target_feature_train_df),
            ]

            test_arr = np.c_[
                transformed_input_test_feature,
                np.array(target_feature_test_df),
            ]

            os.makedirs(
                os.path.dirname(self.data_transformation_config.transformed_train_file_path),
                exist_ok=True,
            )

            np.save(
                self.data_transformation_config.transformed_train_file_path,
                train_arr,
            )

            np.save(
                self.data_transformation_config.transformed_test_file_path,
                test_arr,
            )

            save_object(
                file_path=self.data_transformation_config.transformed_object_file_path,
                obj=preprocessor,
            )

            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
            )

            logging.info(
                f"Data transformation artifact created: {data_transformation_artifact}"
            )

            return data_transformation_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
import os
import sys
import shutil
import pandas as pd

from insurance.constants import SCHEMA_FILE_PATH
from insurance.entity.config_entity import DataValidationConfig
from insurance.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
)
from insurance.exception import InsuranceException
from insurance.logger import logging
from insurance.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self.schema_config = read_yaml_file(SCHEMA_FILE_PATH)

        except Exception as e:
            raise InsuranceException(e, sys)

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            expected_columns = list(self.schema_config["columns"].keys())
            actual_columns = list(dataframe.columns)

            status = len(actual_columns) == len(expected_columns)

            if not status:
                logging.error(
                    f"Column count mismatch. "
                    f"Expected: {len(expected_columns)}, Found: {len(actual_columns)}"
                )

            return status

        except Exception as e:
            raise InsuranceException(e, sys)

    def validate_required_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            expected_columns = list(self.schema_config["columns"].keys())
            actual_columns = list(dataframe.columns)

            missing_columns = [
                column for column in expected_columns if column not in actual_columns
            ]

            if missing_columns:
                logging.error(f"Missing columns found: {missing_columns}")
                return False

            return True

        except Exception as e:
            raise InsuranceException(e, sys)

    def validate_domain_values(self, dataframe: pd.DataFrame) -> bool:
        try:
            domain_values = self.schema_config["domain_values"]

            for column, allowed_values in domain_values.items():
                dataframe[column] = dataframe[column].astype(str).str.strip().str.lower()

                actual_values = set(dataframe[column].dropna().unique())
                allowed_values = set(
                    [str(value).strip().lower() for value in allowed_values]
                )

                invalid_values = actual_values - allowed_values

                if invalid_values:
                    logging.error(
                        f"Invalid values found in column [{column}]: {invalid_values}"
                    )
                    return False

            return True

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logging.info("Data validation started.")

            train_df = pd.read_csv(self.data_ingestion_artifact.trained_file_path)
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)

            train_column_count_status = self.validate_number_of_columns(train_df)
            train_required_column_status = self.validate_required_columns(train_df)
            train_domain_value_status = self.validate_domain_values(train_df)

            test_column_count_status = self.validate_number_of_columns(test_df)
            test_required_column_status = self.validate_required_columns(test_df)
            test_domain_value_status = self.validate_domain_values(test_df)

            train_status = (
                train_column_count_status
                and train_required_column_status
                and train_domain_value_status
            )

            test_status = (
                test_column_count_status
                and test_required_column_status
                and test_domain_value_status
            )

            validation_status = train_status and test_status

            validation_report = {
                "validation_status": validation_status,
                "train_status": {
                    "overall_status": train_status,
                    "column_count_status": train_column_count_status,
                    "required_column_status": train_required_column_status,
                    "domain_value_status": train_domain_value_status,
                    "columns": train_df.columns.tolist(),
                    "shape": train_df.shape,
                },
                "test_status": {
                    "overall_status": test_status,
                    "column_count_status": test_column_count_status,
                    "required_column_status": test_required_column_status,
                    "domain_value_status": test_domain_value_status,
                    "columns": test_df.columns.tolist(),
                    "shape": test_df.shape,
                },
                "message": "Data validation completed.",
            }

            write_yaml_file(
                file_path=self.data_validation_config.drift_report_file_path,
                content=validation_report,
                replace=True,
            )

            if validation_status:
                os.makedirs(
                    self.data_validation_config.valid_data_dir,
                    exist_ok=True,
                )

                shutil.copy(
                    self.data_ingestion_artifact.trained_file_path,
                    self.data_validation_config.valid_train_file_path,
                )

                shutil.copy(
                    self.data_ingestion_artifact.test_file_path,
                    self.data_validation_config.valid_test_file_path,
                )

                logging.info("Valid train and test files copied successfully.")

            else:
                os.makedirs(
                    self.data_validation_config.invalid_data_dir,
                    exist_ok=True,
                )

                shutil.copy(
                    self.data_ingestion_artifact.trained_file_path,
                    self.data_validation_config.invalid_train_file_path,
                )

                shutil.copy(
                    self.data_ingestion_artifact.test_file_path,
                    self.data_validation_config.invalid_test_file_path,
                )

                logging.info("Invalid train and test files copied successfully.")

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                valid_train_file_path=self.data_validation_config.valid_train_file_path,
                valid_test_file_path=self.data_validation_config.valid_test_file_path,
                invalid_train_file_path=self.data_validation_config.invalid_train_file_path,
                invalid_test_file_path=self.data_validation_config.invalid_test_file_path,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
            )

            logging.info(f"Data validation artifact: {data_validation_artifact}")

            return data_validation_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
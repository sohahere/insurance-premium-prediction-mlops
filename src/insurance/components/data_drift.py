import os
import sys
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

from insurance.entity.artifact_entity import DataValidationArtifact
from insurance.exception import InsuranceException
from insurance.logger import logging


class DataDriftDetector:
    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        drift_report_dir: str,
    ):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.drift_report_dir = drift_report_dir

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_data_drift_detection(self) -> str:
        try:
            logging.info("Data drift detection started.")

            reference_df = pd.read_csv(
                self.data_validation_artifact.valid_train_file_path
            )

            current_df = pd.read_csv(
                self.data_validation_artifact.valid_test_file_path
            )

            os.makedirs(self.drift_report_dir, exist_ok=True)

            drift_report_path = os.path.join(
                self.drift_report_dir,
                "data_drift_report.html",
            )

            report = Report(
                [
                    DataDriftPreset(),
                ]
            )

            drift_result = report.run(
                current_data=current_df,
                reference_data=reference_df,
            )

            drift_result.save_html(drift_report_path)

            logging.info(f"Data drift report saved at: {drift_report_path}")

            return drift_report_path

        except Exception as e:
            raise InsuranceException(e, sys)
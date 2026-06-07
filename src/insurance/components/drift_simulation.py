import os
import sys
import numpy as np
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

from insurance.exception import InsuranceException
from insurance.logger import logging


class DriftSimulation:
    def __init__(
        self,
        reference_data_path: str,
        current_data_path: str,
        output_dir: str,
    ):
        try:
            self.reference_data_path = reference_data_path
            self.current_data_path = current_data_path
            self.output_dir = output_dir

        except Exception as e:
            raise InsuranceException(e, sys)

    def create_drifted_data(self) -> str:
        try:
            logging.info("Creating artificial drifted data.")

            current_df = pd.read_csv(self.current_data_path)
            drifted_df = current_df.copy()

            np.random.seed(42)

            drifted_df["age"] = np.clip(
                drifted_df["age"] + np.random.randint(15, 30, size=len(drifted_df)),
                18,
                100,
            )

            drifted_df["bmi"] = np.clip(
                drifted_df["bmi"] + np.random.normal(8, 3, size=len(drifted_df)),
                10,
                60,
            )

            drifted_df["smoker"] = np.random.choice(
                ["yes", "no"],
                size=len(drifted_df),
                p=[0.75, 0.25],
            )

            drifted_df["region"] = np.random.choice(
                ["southeast", "southwest", "northeast", "northwest"],
                size=len(drifted_df),
                p=[0.70, 0.10, 0.10, 0.10],
            )

            os.makedirs(self.output_dir, exist_ok=True)

            drifted_data_path = os.path.join(
                self.output_dir,
                "drifted_data.csv",
            )

            drifted_df.to_csv(drifted_data_path, index=False)

            logging.info(f"Artificial drifted data saved at: {drifted_data_path}")

            return drifted_data_path

        except Exception as e:
            raise InsuranceException(e, sys)

    def generate_drift_report(self, drifted_data_path: str) -> str:
        try:
            logging.info("Generating artificial drift report.")

            reference_df = pd.read_csv(self.reference_data_path)
            drifted_df = pd.read_csv(drifted_data_path)

            drift_report_path = os.path.join(
                self.output_dir,
                "artificial_drift_report.html",
            )

            report = Report(
                [
                    DataDriftPreset(),
                ]
            )

            drift_result = report.run(
                reference_data=reference_df,
                current_data=drifted_df,
            )

            drift_result.save_html(drift_report_path)

            logging.info(
                f"Artificial drift report saved at: {drift_report_path}"
            )

            return drift_report_path

        except Exception as e:
            raise InsuranceException(e, sys)

    def run(self) -> str:
        try:
            drifted_data_path = self.create_drifted_data()
            drift_report_path = self.generate_drift_report(
                drifted_data_path=drifted_data_path
            )

            return drift_report_path

        except Exception as e:
            raise InsuranceException(e, sys)
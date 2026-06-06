import sys
import pandas as pd
from sklearn.metrics import r2_score

from insurance.constants import TARGET_COLUMN
from insurance.entity.config_entity import ModelEvaluationConfig
from insurance.entity.artifact_entity import (
    DataValidationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
)
from insurance.exception import InsuranceException
from insurance.logger import logging
from insurance.utils.main_utils import load_object, write_yaml_file


class ModelEvaluation:
    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
        model_evaluation_config: ModelEvaluationConfig,
    ):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.model_trainer_artifact = model_trainer_artifact
            self.model_evaluation_config = model_evaluation_config

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            logging.info("Model evaluation started.")

            trained_model = load_object(
                self.model_trainer_artifact.trained_model_file_path
            )

            test_df = pd.read_csv(self.data_validation_artifact.valid_test_file_path)

            x_test = test_df.drop(columns=[TARGET_COLUMN], axis=1)
            y_test = test_df[TARGET_COLUMN]

            y_pred = trained_model.predict(x_test)

            trained_model_score = r2_score(y_test, y_pred)

            report = {
                "trained_model_score": float(trained_model_score),
                "model_trainer_test_metrics": self.model_trainer_artifact.test_metric_artifact,
                "is_model_accepted": True,
                "message": "Model accepted because it successfully predicted on validated test data.",
            }

            write_yaml_file(
                file_path=self.model_evaluation_config.report_file_path,
                content=report,
                replace=True,
            )

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=True,
                improved_accuracy=0.0,
                best_model_path="",
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
                report_file_path=self.model_evaluation_config.report_file_path,
            )

            logging.info(f"Model evaluation artifact: {model_evaluation_artifact}")

            return model_evaluation_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
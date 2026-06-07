import sys
from insurance.components.data_drift import DataDriftDetector

from insurance.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
)
from insurance.components.data_ingestion import DataIngestion
from insurance.components.data_validation import DataValidation
from insurance.components.data_transformation import DataTransformation
from insurance.components.model_trainer import ModelTrainer
from insurance.components.model_evaluation import ModelEvaluation
from insurance.components.model_pusher import ModelPusher
from insurance.exception import InsuranceException
from insurance.logger import logging


class TrainingPipeline:
    def __init__(self):
        try:
            self.training_pipeline_config = TrainingPipelineConfig()

        except Exception as e:
            raise InsuranceException(e, sys)

    def start_data_ingestion(self):
        try:
            logging.info("Starting data ingestion stage.")

            data_ingestion_config = DataIngestionConfig(
                training_pipeline_config=self.training_pipeline_config
            )

            data_ingestion = DataIngestion(
                data_ingestion_config=data_ingestion_config
            )

            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

            logging.info("Data ingestion stage completed.")

            return data_ingestion_artifact

        except Exception as e:
            raise InsuranceException(e, sys)

    def start_data_validation(self, data_ingestion_artifact):
        try:
            logging.info("Starting data validation stage.")

            data_validation_config = DataValidationConfig(
                training_pipeline_config=self.training_pipeline_config
            )

            data_validation = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=data_validation_config,
            )

            data_validation_artifact = data_validation.initiate_data_validation()

            logging.info("Data validation stage completed.")

            return data_validation_artifact

        except Exception as e:
            raise InsuranceException(e, sys)

    def start_data_transformation(self, data_validation_artifact):
        try:
            logging.info("Starting data transformation stage.")

            data_transformation_config = DataTransformationConfig(
                training_pipeline_config=self.training_pipeline_config
            )

            data_transformation = DataTransformation(
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=data_transformation_config,
            )

            data_transformation_artifact = (
                data_transformation.initiate_data_transformation()
            )

            logging.info("Data transformation stage completed.")

            return data_transformation_artifact

        except Exception as e:
            raise InsuranceException(e, sys)

    def start_model_trainer(self, data_transformation_artifact):
        try:
            logging.info("Starting model trainer stage.")

            model_trainer_config = ModelTrainerConfig(
                training_pipeline_config=self.training_pipeline_config
            )

            model_trainer = ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=model_trainer_config,
            )

            model_trainer_artifact = model_trainer.initiate_model_trainer()

            logging.info("Model trainer stage completed.")

            return model_trainer_artifact

        except Exception as e:
            raise InsuranceException(e, sys)

    def start_model_evaluation(
        self,
        data_validation_artifact,
        model_trainer_artifact,
    ):
        try:
            logging.info("Starting model evaluation stage.")

            model_evaluation_config = ModelEvaluationConfig(
                training_pipeline_config=self.training_pipeline_config
            )

            model_evaluation = ModelEvaluation(
                data_validation_artifact=data_validation_artifact,
                model_trainer_artifact=model_trainer_artifact,
                model_evaluation_config=model_evaluation_config,
            )

            model_evaluation_artifact = (
                model_evaluation.initiate_model_evaluation()
            )

            logging.info("Model evaluation stage completed.")

            return model_evaluation_artifact

        except Exception as e:
            raise InsuranceException(e, sys)

    def start_model_pusher(self, model_evaluation_artifact):
        try:
            logging.info("Starting model pusher stage.")

            model_pusher_config = ModelPusherConfig(
                training_pipeline_config=self.training_pipeline_config
            )

            model_pusher = ModelPusher(
                model_evaluation_artifact=model_evaluation_artifact,
                model_pusher_config=model_pusher_config,
            )

            model_pusher_artifact = model_pusher.initiate_model_pusher()

            logging.info("Model pusher stage completed.")

            return model_pusher_artifact

        except Exception as e:
            raise InsuranceException(e, sys)

    def run_pipeline(self):
        try:
            logging.info("Training pipeline started.")

            data_ingestion_artifact = self.start_data_ingestion()

            data_validation_artifact = self.start_data_validation(
                data_ingestion_artifact=data_ingestion_artifact
            )

            drift_detector = DataDriftDetector(
                            data_validation_artifact=data_validation_artifact,
                        drift_report_dir=self.training_pipeline_config.artifact_dir,
            )

            drift_report_path = drift_detector.initiate_data_drift_detection()

            logging.info(f"Data drift report generated at: {drift_report_path}")

            data_transformation_artifact = self.start_data_transformation(
                data_validation_artifact=data_validation_artifact
            )

            model_trainer_artifact = self.start_model_trainer(
                data_transformation_artifact=data_transformation_artifact
            )

            model_evaluation_artifact = self.start_model_evaluation(
                data_validation_artifact=data_validation_artifact,
                model_trainer_artifact=model_trainer_artifact,
            )

            model_pusher_artifact = self.start_model_pusher(
                model_evaluation_artifact=model_evaluation_artifact
            )

            logging.info("Training pipeline completed successfully.")

            return model_pusher_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
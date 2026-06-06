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


training_pipeline_config = TrainingPipelineConfig()

data_ingestion = DataIngestion(
    data_ingestion_config=DataIngestionConfig(training_pipeline_config)
)
data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

data_validation = DataValidation(
    data_ingestion_artifact=data_ingestion_artifact,
    data_validation_config=DataValidationConfig(training_pipeline_config),
)
data_validation_artifact = data_validation.initiate_data_validation()

data_transformation = DataTransformation(
    data_validation_artifact=data_validation_artifact,
    data_transformation_config=DataTransformationConfig(training_pipeline_config),
)
data_transformation_artifact = data_transformation.initiate_data_transformation()

model_trainer = ModelTrainer(
    data_transformation_artifact=data_transformation_artifact,
    model_trainer_config=ModelTrainerConfig(training_pipeline_config),
)
model_trainer_artifact = model_trainer.initiate_model_trainer()

model_evaluation = ModelEvaluation(
    data_validation_artifact=data_validation_artifact,
    model_trainer_artifact=model_trainer_artifact,
    model_evaluation_config=ModelEvaluationConfig(training_pipeline_config),
)
model_evaluation_artifact = model_evaluation.initiate_model_evaluation()

model_pusher = ModelPusher(
    model_evaluation_artifact=model_evaluation_artifact,
    model_pusher_config=ModelPusherConfig(training_pipeline_config),
)
model_pusher_artifact = model_pusher.initiate_model_pusher()

print("Model Trainer Artifact:", model_trainer_artifact)
print("Model Evaluation Artifact:", model_evaluation_artifact)
print("Model Pusher Artifact:", model_pusher_artifact)
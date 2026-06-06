from insurance.entity.config_entity import TrainingPipelineConfig, DataIngestionConfig
from insurance.components.data_ingestion import DataIngestion


training_pipeline_config = TrainingPipelineConfig()

data_ingestion_config = DataIngestionConfig(
    training_pipeline_config=training_pipeline_config
)

data_ingestion = DataIngestion(
    data_ingestion_config=data_ingestion_config
)

data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

print(data_ingestion_artifact)
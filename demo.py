from insurance.entity.config_entity import TrainingPipelineConfig, DataIngestionConfig


training_pipeline_config = TrainingPipelineConfig()
data_ingestion_config = DataIngestionConfig(
    training_pipeline_config=training_pipeline_config
)

print("Artifact directory:", training_pipeline_config.artifact_dir)
print("Feature store path:", data_ingestion_config.feature_store_file_path)
print("Train file path:", data_ingestion_config.training_file_path)
print("Test file path:", data_ingestion_config.testing_file_path)
print("Train-test split ratio:", data_ingestion_config.train_test_split_ratio)
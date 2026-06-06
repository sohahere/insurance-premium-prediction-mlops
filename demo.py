from insurance.entity.config_entity import (
    TrainingPipelineConfig,
    DataTransformationConfig,
)


training_pipeline_config = TrainingPipelineConfig()

data_transformation_config = DataTransformationConfig(
    training_pipeline_config=training_pipeline_config
)

print("Data transformation dir:", data_transformation_config.data_transformation_dir)
print("Transformed train path:", data_transformation_config.transformed_train_file_path)
print("Transformed test path:", data_transformation_config.transformed_test_file_path)
print("Preprocessor object path:", data_transformation_config.transformed_object_file_path)
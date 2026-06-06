import os


MONGODB_URL_KEY = "MONGODB_URL"

DATABASE_NAME = "insurance_db"
COLLECTION_NAME = "insurance_data"

TARGET_COLUMN = "charges"

PIPELINE_NAME = "insurance"
ARTIFACT_DIR = "artifacts"
SAVED_MODEL_DIR = "saved_models"

FILE_NAME = "insurance.csv"
TRAIN_FILE_NAME = "train.csv"
TEST_FILE_NAME = "test.csv"

SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")

# Data Ingestion constants
DATA_INGESTION_DIR_NAME = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR = "feature_store"
DATA_INGESTION_INGESTED_DIR = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO = 0.2

# Data Validation constants
DATA_VALIDATION_DIR_NAME = "data_validation"
DATA_VALIDATION_VALID_DIR = "validated"
DATA_VALIDATION_INVALID_DIR = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME = "report.yaml"

# Data Transformation constants
DATA_TRANSFORMATION_DIR_NAME = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR = "transformed_object"

PREPROCESSING_OBJECT_FILE_NAME = "preprocessing.pkl"
TRANSFORMED_TRAIN_FILE_NAME = "train.npy"
TRANSFORMED_TEST_FILE_NAME = "test.npy"

# Model Trainer constants
MODEL_TRAINER_DIR_NAME = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME = "model.pkl"
MODEL_TRAINER_EXPECTED_SCORE = 0.6

MODEL_TRAINER_MODEL_SELECTION_THRESHOLD = 0.005
MODEL_TRAINER_COMPARISON_REPORT_NAME = "model_comparison_report.yaml"

# Model Evaluation constants
MODEL_EVALUATION_DIR_NAME = "model_evaluation"
MODEL_EVALUATION_REPORT_NAME = "evaluation_report.yaml"
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE = 0.02

# Model Pusher constants
MODEL_PUSHER_DIR_NAME = "model_pusher"
MODEL_PUSHER_SAVED_MODEL_DIR = "saved_model"
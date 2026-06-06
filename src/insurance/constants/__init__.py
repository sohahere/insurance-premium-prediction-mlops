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
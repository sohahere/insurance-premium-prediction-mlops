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
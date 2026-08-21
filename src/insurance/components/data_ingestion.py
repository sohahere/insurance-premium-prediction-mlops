import os
import sys
from sklearn.model_selection import train_test_split

from insurance.constants import COLLECTION_NAME
from insurance.data_access.insurance_data import InsuranceData
from insurance.entity.config_entity import DataIngestionConfig
from insurance.entity.artifact_entity import DataIngestionArtifact
from insurance.exception import InsuranceException
from insurance.logger import logging


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
        except Exception as e:
            raise InsuranceException(e, sys)

    def export_data_into_feature_store(self):
        try:
            logging.info("Exporting data from MongoDB to feature store started.")

            insurance_data = InsuranceData()
            dataframe = insurance_data.export_collection_as_dataframe(
                collection_name=COLLECTION_NAME
            )

            feature_store_file_path = self.data_ingestion_config.feature_store_file_path

            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)

            dataframe.to_csv(feature_store_file_path, index=False, header=True)

            logging.info(
                f"Data exported to feature store successfully. "
                f"File path: {feature_store_file_path}"
            )

            return dataframe

        except Exception as e:
            raise InsuranceException(e, sys)

    def split_data_as_train_test(self, dataframe):
        try:
            logging.info("Train-test split started.")

            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42
            )

            dir_path = os.path.dirname(self.data_ingestion_config.training_file_path)
            os.makedirs(dir_path, exist_ok=True)

            train_set.to_csv(
                self.data_ingestion_config.training_file_path,
                index=False,
                header=True
            )

            test_set.to_csv(
                self.data_ingestion_config.testing_file_path,
                index=False,
                header=True
            )

            logging.info(
                f"Train-test split completed. "
                f"Train shape: {train_set.shape}, Test shape: {test_set.shape}"
            )

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_data_ingestion(self):
        try:
            logging.info("Data ingestion component started.")

            dataframe = self.export_data_into_feature_store()

            self.split_data_as_train_test(dataframe=dataframe)

            data_ingestion_artifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path
            )

            logging.info(
                f"Data ingestion artifact created: {data_ingestion_artifact}"
            )

            return data_ingestion_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
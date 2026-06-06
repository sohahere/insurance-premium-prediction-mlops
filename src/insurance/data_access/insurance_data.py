import sys
import pandas as pd

from insurance.configuration.mongo_db_connection import MongoDBClient
from insurance.constants import DATABASE_NAME
from insurance.exception import InsuranceException
from insurance.logger import logging


class InsuranceData:
    """
    This class is responsible for fetching insurance data from MongoDB
    and converting it into a pandas DataFrame.
    """

    def __init__(self):
        try:
            self.mongo_client = MongoDBClient(database_name=DATABASE_NAME)
        except Exception as e:
            raise InsuranceException(e, sys)

    def export_collection_as_dataframe(self, collection_name: str) -> pd.DataFrame:
        try:
            logging.info(f"Exporting collection [{collection_name}] as DataFrame")

            collection = self.mongo_client.database[collection_name]

            data = list(collection.find())

            df = pd.DataFrame(data)

            if "_id" in df.columns:
                df.drop(columns=["_id"], inplace=True)

            logging.info(
                f"Data exported from MongoDB successfully. Shape: {df.shape}"
            )

            return df

        except Exception as e:
            raise InsuranceException(e, sys)
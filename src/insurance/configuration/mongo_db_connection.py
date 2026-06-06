import os
import sys
from dotenv import load_dotenv
from pymongo import MongoClient

from insurance.constants import MONGODB_URL_KEY
from insurance.exception import InsuranceException
from insurance.logger import logging


load_dotenv(".env", override=True)


class MongoDBClient:
    client = None

    def __init__(self, database_name: str = None) -> None:
        try:
            if MongoDBClient.client is None:
                mongodb_url = os.getenv(MONGODB_URL_KEY)

                if mongodb_url is None:
                    raise Exception(f"Environment variable {MONGODB_URL_KEY} is not set.")

                MongoDBClient.client = MongoClient(
                    mongodb_url,
                    serverSelectionTimeoutMS=10000
                )

                MongoDBClient.client.admin.command("ping")
                logging.info("MongoDB connection established successfully.")

            self.client = MongoDBClient.client
            self.database = self.client[database_name] if database_name else None

        except Exception as e:
            raise InsuranceException(e, sys)
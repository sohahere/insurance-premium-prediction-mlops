from insurance.constants import DATABASE_NAME
from insurance.configuration.mongo_db_connection import MongoDBClient


mongo_client = MongoDBClient(database_name=DATABASE_NAME)

print("MongoDB reusable connection module is working.")
print("Database name:", mongo_client.database.name)
import os
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(".env", override=True)

MONGODB_URL = os.getenv("MONGODB_URL")

if MONGODB_URL is None:
    raise ValueError("MONGODB_URL not found in .env file")

DATA_FILE_PATH = "notebook/insurance.csv"
DATABASE_NAME = "insurance_db"
COLLECTION_NAME = "insurance_data"

print("Reading CSV file...")
df = pd.read_csv(DATA_FILE_PATH)

print(f"CSV shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

records = df.to_dict(orient="records")

print("Connecting to MongoDB...")
client = MongoClient(MONGODB_URL, serverSelectionTimeoutMS=10000)

client.admin.command("ping")
print("MongoDB connection successful")

db = client[DATABASE_NAME]
collection = db[COLLECTION_NAME]

print("Clearing old records from collection...")
collection.delete_many({})

print("Uploading records...")
collection.insert_many(records)

record_count = collection.count_documents({})

print(f"Uploaded records: {record_count}")

if record_count == len(df):
    print("Data upload verified successfully")
else:
    raise ValueError("Record count mismatch after upload")
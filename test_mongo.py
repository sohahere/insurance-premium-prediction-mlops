import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(".env", override=True)

url = os.getenv("MONGODB_URL")

if url is None:
    raise ValueError("MONGODB_URL not found")

print("URL loaded from .env")
print("Trying MongoDB connection...")

client = MongoClient(url, serverSelectionTimeoutMS=10000)

print(client.admin.command("ping"))
print("MongoDB connected successfully")
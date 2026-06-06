from insurance.constants import COLLECTION_NAME
from insurance.data_access.insurance_data import InsuranceData


insurance_data = InsuranceData()

df = insurance_data.export_collection_as_dataframe(
    collection_name=COLLECTION_NAME
)

print(df.head())
print("Shape:", df.shape)
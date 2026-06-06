from insurance.constants import SCHEMA_FILE_PATH
from insurance.utils.main_utils import read_yaml_file


schema = read_yaml_file(SCHEMA_FILE_PATH)

print(schema)
print("Schema file loaded successfully.")
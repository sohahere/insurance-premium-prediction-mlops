import os
from pathlib import Path

project_name = "insurance"

list_of_files = [
    ".github/workflows/ci.yaml",

    "notebook/.gitkeep",
    "config/schema.yaml",

    "src/__init__.py",
    f"src/{project_name}/__init__.py",

    f"src/{project_name}/constants/__init__.py",
    f"src/{project_name}/logger/__init__.py",
    f"src/{project_name}/exception/__init__.py",

    f"src/{project_name}/configuration/__init__.py",
    f"src/{project_name}/configuration/mongo_db_connection.py",

    f"src/{project_name}/data_access/__init__.py",
    f"src/{project_name}/data_access/insurance_data.py",

    f"src/{project_name}/entity/__init__.py",
    f"src/{project_name}/entity/config_entity.py",
    f"src/{project_name}/entity/artifact_entity.py",
    f"src/{project_name}/entity/estimator.py",

    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/components/data_ingestion.py",
    f"src/{project_name}/components/data_validation.py",
    f"src/{project_name}/components/data_transformation.py",
    f"src/{project_name}/components/model_trainer.py",
    f"src/{project_name}/components/model_evaluation.py",
    f"src/{project_name}/components/model_pusher.py",

    f"src/{project_name}/pipeline/__init__.py",
    f"src/{project_name}/pipeline/training_pipeline.py",
    f"src/{project_name}/pipeline/prediction_pipeline.py",

    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/main_utils.py",

    "artifacts/.gitkeep",
    "saved_models/.gitkeep",

    "app.py",
    "streamlit_app.py",
    "demo.py",

    "setup.py",
    "pyproject.toml",
    "requirements.txt",

    "Dockerfile",
    ".dockerignore",
    ".gitignore",
    "README.md",
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)

    if filedir:
        os.makedirs(filedir, exist_ok=True)

    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        with open(filepath, "w") as f:
            pass

print("Project template created successfully.")
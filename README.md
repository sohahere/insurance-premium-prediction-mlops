# Insurance Premium Prediction MLOps System

An end-to-end production-style MLOps project for predicting medical insurance charges using MongoDB, modular ML pipelines, MLflow experiment tracking, data drift monitoring, local SHAP explainability, FastAPI, Streamlit, Docker, GitHub Actions CI, and Streamlit Cloud deployment.

---

## Live Demo & Links

- **Live Streamlit App:** [Open App](https://insurance-premium-prediction-mlops-awtpzbqmlh6zvt2htqdb4u.streamlit.app/)
- **GitHub Repository:** [View Repository](https://github.com/sohahere/insurance-premium-prediction-mlops)
- **FastAPI Docs:** Runs locally at `http://127.0.0.1:8000/docs`
- **Dockerized API:** Runs locally using Docker on port `8000`

---

## Project Highlights

- Built a complete modular ML pipeline from data ingestion to model deployment.
- Used **MongoDB Atlas** as the data source instead of directly reading CSV during training.
- Implemented **logging and custom exception handling** for production-style debugging.
- Added **data validation** using a YAML schema contract.
- Performed **feature engineering and preprocessing** using Scikit-learn pipelines.
- Tracked experiments, hyperparameters, metrics, and model artifacts using **MLflow**.
- Used **RandomizedSearchCV** for hyperparameter tuning.
- Implemented smart model selection to prefer simpler models when performance difference is very small.
- Added **Evidently AI** data drift reports and artificial drift simulation.
- Added a **local SHAP explainability demo** to explain individual predictions in simple language.
- Served predictions using **FastAPI** and deployed public UI using **Streamlit Cloud**.
- Dockerized the FastAPI service and added **GitHub Actions CI**.

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Package / Project Management | uv, pyproject.toml |
| Database | MongoDB Atlas |
| Data Processing | Pandas, NumPy |
| ML Models | Scikit-learn, XGBoost |
| Experiment Tracking | MLflow |
| Data Drift Monitoring | Evidently AI |
| Model Explainability | SHAP |
| API | FastAPI, Pydantic, Uvicorn |
| UI | Streamlit |
| Containerization | Docker |
| CI | GitHub Actions |
| Deployment | Streamlit Cloud |

---

## System Architecture

```mermaid
flowchart TD
    A[CSV Dataset] --> B[MongoDB Atlas]
    B --> C[Data Ingestion]
    C --> D[Data Validation]
    D --> E[Data Drift Detection]
    E --> F[Data Transformation]
    F --> G[Model Training]

    G --> H[MLflow Experiment Tracking]
    G --> I[Hyperparameter Tuning]
    G --> J[Smart Model Selection]

    J --> K[Model Evaluation]
    K --> L[Model Pusher]
    L --> M[saved_models/model.pkl]

    M --> N[Prediction Pipeline]
    N --> O[FastAPI API]
    N --> P[Streamlit UI]

    O --> Q[Dockerized API]
    Q --> R[GitHub Actions CI]

    P --> S[Streamlit Cloud Deployment]

    M --> T[Local SHAP Explainability Demo]
```

The project follows a production-style machine learning workflow. The training side handles data ingestion, validation, transformation, model training, experiment tracking, evaluation, and model pushing. The serving side loads the accepted model and exposes predictions through FastAPI and Streamlit.

```text
MongoDB → Data Ingestion → Data Validation → Data Drift Detection
        → Data Transformation → Model Training → Model Evaluation
        → Model Pusher → Prediction Pipeline → FastAPI / Streamlit
```

SHAP explainability is implemented separately as a local demo. It is intentionally not part of the deployed Streamlit app, FastAPI Docker image, or main CI pipeline so that the public prediction app remains lightweight.

---

## Pipeline Workflow

### 1. Data Ingestion

The original insurance CSV dataset is uploaded into MongoDB Atlas. The pipeline fetches data from MongoDB and stores it as pipeline artifacts.

Outputs:

```text
feature_store/insurance.csv
ingested/train.csv
ingested/test.csv
```

### 2. Data Validation

The validation component checks whether the incoming data follows the expected schema.

Validation checks include:

- required columns
- column count
- categorical value domains
- train/test schema consistency

A `schema.yaml` file acts as the data contract.

### 3. Data Drift Detection

Evidently AI is used to compare reference data with current data.

The project includes:

- normal train/test drift report
- artificial drift simulation report

Artificial drift was created by changing age, BMI, smoker ratio, and region distribution to demonstrate how production data drift can be detected.

### 4. Data Transformation

Feature engineering includes:

```text
bmi_category
age_group
is_obese
smoker_obese_interaction
```

Preprocessing includes:

- scaling numerical columns
- one-hot encoding categorical columns
- saving the preprocessing object for inference

### 5. Model Training

Multiple models are trained and compared:

- Linear Regression
- Lasso
- Ridge
- Random Forest
- Gradient Boosting
- XGBoost

Hyperparameter tuning is performed using `RandomizedSearchCV`.

### 6. Experiment Tracking

MLflow tracks:

- model name
- hyperparameters
- train metrics
- test metrics
- model artifacts

### 7. Smart Model Selection

The project does not blindly select the most complex model.

Although XGBoost achieved the highest R2 by a very small margin, Lasso was selected because it was within the defined R2 threshold and is simpler, regularized, faster, and more interpretable.

### 8. Model Evaluation and Pushing

The accepted model is evaluated and pushed to:

```text
saved_models/model.pkl
```

This final model is used by the prediction pipeline, FastAPI service, Streamlit app, and local SHAP explainability demo.

---

## Demo Evidence

This section shows proof that the major parts of the system are working: deployed UI, FastAPI prediction endpoint, MLflow tracking, drift monitoring, Dockerized API, GitHub Actions CI, and local SHAP explainability.

### 1. Live Streamlit Prediction App

The Streamlit app provides a user-facing interface where users can enter customer details and receive real-time insurance charge predictions. Height and weight are used to calculate BMI before sending the final input to the prediction pipeline.

![Streamlit App](assets/streamlit_app.png)

---

### 2. FastAPI Swagger Prediction Endpoint

The FastAPI service exposes a `/predict` endpoint. It accepts JSON input, validates request data using Pydantic, loads the trained model from `saved_models/model.pkl`, and returns predicted insurance charges.

![FastAPI Swagger](assets/fastapi_swagger.png)

Example request:

```json
{
  "age": 29,
  "sex": "female",
  "bmi": 27.5,
  "children": 1,
  "smoker": "no",
  "region": "southeast"
}
```

Example response:

```json
{
  "input": {
    "age": 29,
    "sex": "female",
    "bmi": 27.5,
    "children": 1,
    "smoker": "no",
    "region": "southeast"
  },
  "predicted_insurance_charges": 5550.52
}
```

---

### 3. MLflow Experiment Tracking

MLflow was used to track experiments across multiple models. Each run logs model parameters, tuned hyperparameters, train metrics, test metrics, and model artifacts.

![MLflow Runs](assets/mlflow_runs.png)

Models tracked in MLflow:

- Linear Regression
- Lasso
- Ridge
- Random Forest
- Gradient Boosting
- XGBoost

This helped compare models systematically instead of selecting a model blindly.

---

### 4. Normal Data Drift Report

Evidently AI was used to compare reference training data with current/test data and generate a drift monitoring report.

![Data Drift Report](assets/data_drift_report.png)

Since train and test data come from the same original dataset, major drift is usually not expected here. This report confirms that the drift monitoring setup works.

---

### 5. Artificial Data Drift Simulation

To demonstrate a real production drift scenario, artificial drift was created by shifting:

- age distribution
- BMI distribution
- smoker ratio
- region distribution

![Artificial Drift Report](assets/artificial_drift_report.png)

This simulates a situation where future production data no longer follows the same distribution as the training data.

---

### 6. Dockerized FastAPI Service

The FastAPI service was containerized using Docker and tested locally through Swagger UI.

![Docker FastAPI](assets/docker_fastapi.png)

This proves that the API can run outside the local Python environment in a reproducible containerized setup.

---

### 7. GitHub Actions CI Pipeline

GitHub Actions validates the project automatically on every push.

The CI pipeline checks:

- dependency installation
- FastAPI app import
- training pipeline import
- prediction pipeline import
- Docker image build

![GitHub Actions CI](assets/github_actions_ci.png)

This ensures that new code changes do not break the core project setup.

---

### 8. Local SHAP Explainability Demo

SHAP was added as a local explainability demo to explain individual predictions in simple language.

The deployed Streamlit app is kept lightweight and only returns fast predictions. The SHAP explanation app is run locally because SHAP can be heavier and is mainly used for model interpretation.

The local SHAP demo is designed for two audiences:

| User Type | What They See |
|---|---|
| Non-technical user | Simple explanation of why the prediction increased or decreased |
| Technical user | SHAP waterfall plot and transformed feature impact values |

#### User Input and Prediction

The local SHAP app accepts customer details, calculates BMI, and predicts insurance charges.

![SHAP Demo - Input and Prediction](assets/shap_1.png)

#### Simple Explanation for Normal Users

Instead of only showing technical SHAP values, the app converts the explanation into simple language. It tells the user which factors increased or reduced the predicted insurance charge.

![SHAP Demo - Simple Explanation](assets/shap_2.png)

#### Technical SHAP Details

For technical users, the app also provides SHAP-based explanation details such as feature impact and waterfall-style contribution.

![SHAP Demo - Technical Explanation](assets/shap_3.png)

#### Global SHAP Summary

A SHAP summary plot was also generated to understand the overall feature importance of the trained model.

![SHAP Summary Plot](assets/shap_summary.png)

SHAP is implemented as a separate local explainability demo and is not part of the deployed Streamlit app, FastAPI Docker image, or main CI pipeline. This keeps the production demo lightweight while still showing model interpretability.


---

## Model Training and Selection

The model training component was designed to compare multiple machine learning models instead of relying on a single algorithm.

### Models Trained

| Model | Purpose |
|---|---|
| Linear Regression | Simple baseline model |
| Lasso Regression | Regularized linear model with feature selection effect |
| Ridge Regression | Regularized linear model to reduce overfitting |
| Random Forest | Tree-based ensemble model |
| Gradient Boosting | Boosting-based ensemble model |
| XGBoost | Advanced gradient boosting model |

Hyperparameter tuning was performed using `RandomizedSearchCV`.

### Final Model Performance

Final selected model:

```text
Lasso Regression
```

Test metrics:

| Metric | Value |
|---|---:|
| MAE | 2433.84 |
| RMSE | 4404.64 |
| R2 Score | 0.8750 |

### Why Lasso Was Selected Instead of XGBoost

During experimentation, XGBoost achieved the highest test R2 score by a very small margin. However, the improvement over Lasso was not significant enough to justify using a more complex model.

A smart model selection rule was added:

```text
If a simpler model is within 0.005 R2 score of the top model,
prefer the simpler and more interpretable model.
```

Lasso was selected because:

- it was very close to XGBoost in test performance
- it is simpler and faster
- it is regularized, which helps reduce overfitting
- it is easier to explain in a business setting
- it is more suitable for a small structured tabular dataset

This decision shows that the project does not blindly chase the highest metric. It considers model simplicity, interpretability, and production suitability.

---

## Project Structure

The project follows a modular source-code structure instead of keeping everything inside notebooks.

```text
insurance-premium-prediction-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yaml
│
├── assets/
│   ├── artificial_drift_report.png
│   ├── data_drift_report.png
│   ├── docker_fastapi.png
│   ├── fastapi_swagger.png
│   ├── github_actions_ci.png
│   ├── mlflow_runs.png
│   ├── shap_1.png
│   ├── shap_2.png
│   ├── shap_3.png
│   ├── shap_summary.png
│   └── streamlit_app.png
│
├── config/
│   └── schema.yaml
│
├── saved_models/
│   └── model.pkl
│
├── src/
│   └── insurance/
│       ├── components/
│       │   ├── data_ingestion.py
│       │   ├── data_validation.py
│       │   ├── data_transformation.py
│       │   ├── model_trainer.py
│       │   ├── model_evaluation.py
│       │   ├── model_pusher.py
│       │   ├── data_drift.py
│       │   └── drift_simulation.py
│       │
│       ├── configuration/
│       │   └── mongo_db_connection.py
│       │
│       ├── constants/
│       │   └── __init__.py
│       │
│       ├── data_access/
│       │   └── insurance_data.py
│       │
│       ├── entity/
│       │   ├── config_entity.py
│       │   ├── artifact_entity.py
│       │   └── estimator.py
│       │
│       ├── exception/
│       │   └── __init__.py
│       │
│       ├── logger/
│       │   └── __init__.py
│       │
│       ├── pipeline/
│       │   ├── training_pipeline.py
│       │   └── prediction_pipeline.py
│       │
│       └── utils/
│           └── main_utils.py
│
├── app.py
├── streamlit_app.py
├── local_shap_demo.py
├── drift_demo.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── setup.py
└── README.md
```

### Why This Structure Was Used

| Folder / File | Purpose |
|---|---|
| `components/` | Contains individual ML pipeline stages such as ingestion, validation, transformation, training, evaluation, and pushing. |
| `entity/config_entity.py` | Stores configuration classes for pipeline components. |
| `entity/artifact_entity.py` | Stores artifact classes returned by pipeline components. |
| `entity/estimator.py` | Wraps preprocessing and trained model together for consistent inference. |
| `pipeline/training_pipeline.py` | Orchestrates the complete training workflow. |
| `pipeline/prediction_pipeline.py` | Loads the final saved model and generates predictions for new input. |
| `configuration/` | Handles external service connections such as MongoDB. |
| `data_access/` | Fetches data from MongoDB and converts it into a Pandas DataFrame. |
| `logger/` | Centralized logging setup. |
| `exception/` | Custom exception handling for better debugging. |
| `utils/` | Reusable helper functions for saving/loading objects and YAML files. |
| `app.py` | FastAPI application for prediction and training routes. |
| `streamlit_app.py` | Public Streamlit UI for prediction. |
| `local_shap_demo.py` | Local-only Streamlit app for SHAP explainability. |
| `Dockerfile` | Containerizes the FastAPI service. |
| `.github/workflows/ci.yaml` | GitHub Actions CI pipeline. |
| `requirements-dev.txt` | Development-only dependencies such as SHAP and matplotlib. |

---

## How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/sohahere/insurance-premium-prediction-mlops.git
cd insurance-premium-prediction-mlops
```

### 2. Create Virtual Environment Using uv

```bash
uv venv
```

### 3. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
uv pip install -r requirements.txt
```

### 5. Run FastAPI App

```bash
uvicorn app:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

### 6. Test Prediction API

Use this sample input in `/predict`:

```json
{
  "age": 45,
  "sex": "male",
  "bmi": 34.5,
  "children": 3,
  "smoker": "yes",
  "region": "southeast"
}
```

### 7. Run Streamlit App

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

### 8. Run Training Pipeline

```bash
python demo.py
```

This triggers the complete training pipeline:

```text
Data Ingestion → Data Validation → Data Drift Detection → Data Transformation
→ Model Training → Model Evaluation → Model Pusher
```

### 9. Run Artificial Drift Demo

```bash
python drift_demo.py
```

This generates:

```text
artifacts/drift_simulation/artificial_drift_report.html
```


### 10. Run Local SHAP Explainability Demo

Install development dependencies:

```bash
uv pip install -r requirements-dev.txt
```

Run the local SHAP app:

```bash
streamlit run local_shap_demo.py
```

This demo explains individual predictions using simple language and technical SHAP details.

---

## Docker Usage

The FastAPI service is containerized using Docker so that it can run consistently across different environments.

### Build Docker Image

```bash
docker build -t insurance-mlops-api .
```

### Run Docker Container

```bash
docker run -p 8000:8000 insurance-mlops-api
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

### Why Docker Was Used

Docker solves the "it works on my machine" problem by packaging the application, dependencies, source code, and runtime environment into one container.

In this project, Docker is used to run the FastAPI prediction service with the trained model included inside the image.

### Docker Scope

Docker is used only for the FastAPI prediction service. SHAP is not required inside the Docker image because explainability is handled separately through a local demo.

---

## CI/CD

### Continuous Integration

GitHub Actions is used for Continuous Integration.

On every push, the CI pipeline:

- checks out the repository
- sets up Python
- installs dependencies
- verifies FastAPI app import
- verifies training pipeline import
- verifies prediction pipeline import
- builds the Docker image

Workflow file:

```text
.github/workflows/ci.yaml
```

This helps ensure that new code changes do not break the project setup.

### Continuous Deployment

The Streamlit UI is deployed using Streamlit Community Cloud.

Whenever changes are pushed to GitHub, Streamlit Cloud can automatically rebuild and redeploy the app from the selected branch.

In this project:

| Part | Deployment Status |
|---|---|
| Streamlit UI | Publicly deployed on Streamlit Cloud |
| FastAPI API | Dockerized and tested locally |
| Docker Image | Built and validated through GitHub Actions |
| Local SHAP Explainability | Runs locally only |
| Full backend CD | Future improvement |

This is an honest free-tier deployment setup: the user-facing Streamlit app is publicly deployed, while the FastAPI backend is containerized and CI-validated.

SHAP is not included in the main CI pipeline because it is a local development/demo dependency, not a production serving dependency.

---

## Deployment

The public prediction UI is deployed on Streamlit Cloud.

Live app:

```text
https://insurance-premium-prediction-mlops-awtpzbqmlh6zvt2htqdb4u.streamlit.app/
```

The deployed app loads the trained model from:

```text
saved_models/model.pkl
```

and allows users to enter customer details and receive real-time insurance charge predictions.

FastAPI can be run locally or inside Docker for API-based predictions. The SHAP app is intentionally kept local to avoid making the deployed app heavy.

---

## Important Problems Faced and Solutions

This project involved several real debugging issues that commonly happen in production ML systems.

### 1. MongoDB Authentication Error

**Problem**

While connecting to MongoDB Atlas, the connection initially failed with an authentication error.

```text
bad auth : authentication failed
```

**Root Cause**

The MongoDB connection string still had an incorrect password or placeholder password.

**Solution**

I reset the database user password in MongoDB Atlas, updated the `.env` file, and tested the connection using:

```python
client.admin.command("ping")
```

Once the ping returned:

```text
{'ok': 1}
```

the MongoDB connection was confirmed.

**Learning**

Environment variables and secret management are critical in real-world projects. Credentials should not be hardcoded in source code.

### 2. MongoDB DNS / SRV Resolution Issue

**Problem**

At one point, MongoDB connection failed with a DNS timeout error.

```text
dns.resolver.LifetimeTimeout
```

**Root Cause**

The system was unable to resolve the MongoDB Atlas SRV connection string at that moment.

**Solution**

I verified the SRV record using DNS lookup and later confirmed the connection using a separate MongoDB test script.

**Learning**

Cloud database connections can fail because of DNS/network issues, not just code bugs. Debugging should separate network problems from application logic problems.

### 3. Logger Import Error

**Problem**

While testing the logger, Python raised:

```text
ImportError: cannot import name 'logging' from insurance.logger
```

**Root Cause**

The `logger/__init__.py` file did not expose the expected `logging` object correctly.

**Solution**

I fixed the logger module so that:

```python
from insurance.logger import logging
```

works consistently across the project.

**Learning**

Centralized logging should be tested early because every component depends on it for debugging.

### 4. Custom Exception Testing

**Problem**

A test error such as division by zero needed to produce a detailed custom exception.

```text
ZeroDivisionError: division by zero
```

**Solution**

The custom exception module wrapped the original error and showed:

- script name
- line number
- actual error message

Example:

```text
Error occurred in python script name [...] line number [9] error message [division by zero]
```

**Learning**

Custom exceptions make debugging faster because they show exactly where the error occurred.

### 5. YAML Boolean Issue in Data Validation

**Problem**

Data validation failed even though the dataset contained correct values like:

```text
yes
no
```

**Root Cause**

YAML can interpret unquoted `yes` and `no` as boolean values.

So this:

```yaml
smoker:
  - yes
  - no
```

can be interpreted as:

```text
True / False
```

instead of strings.

**Solution**

I fixed the schema by quoting categorical values:

```yaml
smoker:
  - "yes"
  - "no"
```

**Learning**

Schema files must be written carefully. Small formatting issues can break validation logic.

### 6. Data Validation Failed Because of Domain Values

**Problem**

The validation artifact returned:

```text
validation_status=False
```

**Root Cause**

The domain values in `schema.yaml` did not exactly match the actual dataset values.

Actual values were:

```text
sex: female, male
smoker: no, yes
region: northwest, northeast, southeast, southwest
```

**Solution**

I inspected the dataset using Pandas:

```python
print(df["sex"].unique())
print(df["smoker"].unique())
print(df["region"].unique())
```

Then updated the schema correctly.

**Learning**

Validation should be based on actual data profiling, not assumptions.

### 7. Training-Serving Skew

**Problem**

Model evaluation failed with this error:

```text
columns are missing: {'smoker_obese_interaction', 'age_group', 'bmi_category', 'is_obese'}
```

**Root Cause**

During training, feature engineering created new columns:

```text
bmi_category
age_group
is_obese
smoker_obese_interaction
```

But during evaluation/prediction, raw input data was passed directly to the saved model.

This caused a mismatch between training-time features and prediction-time features.

**Solution**

I moved the same feature engineering logic into the `InsuranceModel` wrapper so that both training and inference use consistent transformations.

**Learning**

This is a classic production ML problem called **training-serving skew**. The model must receive the same type of features during training and prediction.

### 8. XGBoost Selected by Metric but Lasso Selected for Production

**Problem**

The automated trainer initially selected XGBoost because it had the highest test R2 score.

**Observation**

XGBoost had only a tiny improvement over Lasso.

**Solution**

I added a smart model selection rule:

```text
If a simpler model is within 0.005 R2 score of the top model,
prefer the simpler and more interpretable model.
```

Final selected model:

```text
Lasso Regression
```

**Learning**

In production ML, the best model is not always the most complex model. Interpretability, stability, inference speed, and maintainability also matter.

### 9. MLflow Warning During Model Logging

**Problem**

MLflow showed warnings about pickle/cloudpickle model serialization.

**Root Cause**

Scikit-learn models are commonly saved using Python serialization formats, which should only be loaded from trusted sources.

**Solution**

Since the model is trained and loaded within this trusted project environment, the warning is acceptable for this demo. For stricter production environments, safer formats such as `skops` can be explored.

**Learning**

Model serialization has security implications and should be handled carefully in production.

### 10. Docker Host Confusion

**Problem**

After running Docker, opening this URL did not work:

```text
http://0.0.0.0:8000
```

**Root Cause**

`0.0.0.0` is used inside the container to listen on all interfaces. It is not the browser URL.

**Solution**

The correct browser URL is:

```text
http://127.0.0.1:8000/docs
```

**Learning**

Inside Docker, services bind to `0.0.0.0`, but users access them through `localhost` or `127.0.0.1`.

### 11. Data Drift Demonstration

**Problem**

Train/test drift did not show major drift because both came from the same dataset.

**Solution**

I created an artificial drift simulation by changing:

- age distribution
- BMI distribution
- smoker ratio
- region distribution

Then Evidently detected drift in those shifted features.

**Learning**

In real production, drift should be monitored using incoming production data, not just train/test splits.

---


### 12. Keeping SHAP Separate from Deployment

**Problem**

SHAP can make the deployed app heavier and slower if it is added directly to the production dependencies.

**Solution**

I implemented SHAP as a separate local explainability demo using `local_shap_demo.py` and development dependencies in `requirements-dev.txt`.

**Learning**

Explainability is important, but production systems should be designed carefully. Heavy analysis tools can be kept separate from lightweight prediction services.

---

## Design Decisions and Tool Choices

This section explains why specific tools were used and why some tools were intentionally not added to the production path.

### Why MongoDB Atlas?

MongoDB Atlas was used as the data source to simulate a real business environment where data usually comes from a database instead of a local CSV file.

In this project:

```text
CSV dataset → uploaded to MongoDB Atlas → fetched by training pipeline
```

This makes the workflow closer to production systems where the ML pipeline connects to a database for data ingestion.

### Why MLflow?

MLflow was used for experiment tracking.

It helped track:

- model parameters
- tuned hyperparameters
- training metrics
- testing metrics
- model artifacts

This made model comparison easier and more systematic.

Without MLflow, model comparison would depend on manually checking notebook outputs or terminal logs.

### Why Evidently AI?

Evidently AI was used for data drift monitoring.

In production, the model may start receiving data that is different from the training data. For example:

- users may become older on average
- BMI distribution may change
- smoker ratio may increase
- region distribution may shift

Evidently helps detect these changes by comparing reference data with current data.

### Why FastAPI?

FastAPI was used to expose the trained model as an API.

It provides:

- fast API development
- automatic Swagger documentation
- request validation using Pydantic
- clean `/predict` endpoint for model inference

This makes the model usable by other systems, not just notebooks.

### Why Streamlit?

Streamlit was used to build a simple user-facing web app.

It allows recruiters or users to test the model without using Swagger or writing code.

The public Streamlit app acts as the deployed demo for this project.

### Why Docker?

Docker was used to containerize the FastAPI service.

It ensures that the API can run in a consistent environment with all dependencies installed.

Docker helps avoid environment issues such as:

```text
works on my machine but fails on another machine
```

### Why GitHub Actions?

GitHub Actions was used for Continuous Integration.

On every push, it checks whether:

- dependencies install correctly
- FastAPI app can be imported
- training pipeline can be imported
- prediction pipeline can be imported
- Docker image can be built

This helps catch errors early when code changes are pushed.


### Why SHAP Is Local Only?

SHAP was used to explain model predictions, but it was intentionally kept as a local demo instead of being added to the deployed app.

Reasons:

- SHAP can be computationally heavier than normal prediction.
- The deployed Streamlit app should remain fast and simple.
- The FastAPI Docker image should focus only on serving predictions.
- CI should remain lightweight and focused on core project health.
- SHAP screenshots in the README still prove that explainability was implemented and tested.

This gives the project both model interpretability and lightweight deployment.

### Why Lasso Instead of XGBoost?

XGBoost achieved the highest R2 score by a very small margin, but Lasso was selected because it was simpler and nearly equal in performance.

The model selection rule was:

```text
If a simpler model is within 0.005 R2 score of the top model,
prefer the simpler and more interpretable model.
```

This makes the final model easier to explain and maintain.

### Why DVC Was Not Used in This Version?

DVC was not used in this version because the dataset is small and MongoDB Atlas is already used as the central data source.

For this project:

```text
Git → tracks code
MongoDB → acts as the data source
MLflow → tracks experiments and model runs
saved_models/model.pkl → stores final deployable model
```

DVC would be useful in a future version if:

- the dataset becomes large
- multiple dataset versions need to be tracked
- raw and transformed data need version control
- the team wants reproducible data pipelines
- data is stored in remote storage like S3, Google Drive, or Azure Blob

So DVC was intentionally skipped to keep the first version focused and practical.

### Why Full FastAPI CD Was Not Added?

The FastAPI service is Dockerized and CI-validated, but it is not deployed as a separate public backend in this version.

Current deployment setup:

| Component | Status |
|---|---|
| Streamlit UI | Publicly deployed |
| FastAPI | Runs locally and inside Docker |
| Docker Build | Verified by GitHub Actions |
| Local SHAP Demo | Runs locally only |
| Full backend CD | Future improvement |

This was done to keep the project free while still demonstrating deployment, Docker, CI, and explainability.

---

## Future Improvements

The current version demonstrates a complete free-tier MLOps workflow. The following improvements can be added in future versions to make it even closer to a real production system.

### 1. Add DVC for Data Versioning

DVC can be added to version-control raw data, processed data, and pipeline stages.

This would be useful when:

- dataset size becomes large
- multiple versions of the dataset need to be tracked
- the team wants reproducible experiments
- data is stored in remote storage such as S3, Google Drive, or Azure Blob

In this version, DVC was not added because the dataset is small and MongoDB Atlas is already used as the central data source.

### 2. Add Automated Retraining

Currently, the training pipeline can be triggered manually.

A future version can automatically retrain the model when:

- new data is added to MongoDB
- data drift is detected
- model performance drops below a threshold
- scheduled retraining time is reached

Example:

```text
New Data → Drift Detected → Trigger Training Pipeline → Evaluate New Model → Push If Better
```

### 3. Add Prediction Logging

The app can store every prediction request and response in a database.

Example logged fields:

```text
age
sex
bmi
children
smoker
region
predicted_charges
timestamp
model_version
```

This would help in monitoring real-world usage and analyzing production behavior.

### 4. Add Model Versioning

Currently, the final model is stored as:

```text
saved_models/model.pkl
```

A future version can save models with timestamps or version numbers:

```text
saved_models/model_v1.pkl
saved_models/model_v2.pkl
saved_models/model_v3.pkl
```

This would make rollback easier if a newly deployed model performs poorly.

### 5. Add Production Data Drift Monitoring

The current project includes both normal train/test drift detection and artificial drift simulation.

In a real production system, drift monitoring can run on actual incoming prediction data.

Example:

```text
Training Data → Reference Dataset
Production Requests → Current Dataset
Evidently → Drift Report → Alert / Retraining Decision
```

### 6. Deploy FastAPI Backend Publicly

In this version:

- Streamlit UI is publicly deployed
- FastAPI is Dockerized and tested locally
- Docker build is validated by GitHub Actions

A future version can deploy FastAPI separately using:

- Render
- Railway
- Fly.io
- AWS EC2
- Azure App Service

This would allow the Streamlit frontend to call a public FastAPI backend.

### 7. Add Docker Compose

Docker Compose can be added to run multiple services together.

Possible services:

- FastAPI app
- Streamlit app
- MLflow server
- MongoDB
- monitoring service

This would make local production-like setup easier.

### 8. Add Unit Tests

Unit tests can be added for:

- data validation
- feature engineering
- prediction pipeline
- API endpoints
- utility functions

This would make the CI pipeline stronger.

### 9. Add Cloud Model Registry

Instead of storing the final model locally, future versions can use:

- AWS S3
- Google Cloud Storage
- Azure Blob Storage
- MLflow Model Registry

---

## Security and Secret Management

Sensitive credentials such as the MongoDB connection URL are not hardcoded in the source code.

The project uses environment variables for secrets:

```text
MONGODB_URL
```

A local `.env` file is used during development, but it is not pushed to GitHub.

The `.gitignore` file excludes:

```text
.env
logs/
artifacts/
mlruns/
.venv/
```

Only the final deployable model is tracked:

```text
saved_models/model.pkl
```

This is done so that the deployed Streamlit app and Dockerized FastAPI service can load the trained model without requiring access to the full training artifacts.

### Why `.env` Is Not Pushed

The `.env` file can contain private credentials such as:

- database username
- database password
- MongoDB connection string
- API keys

Pushing these to GitHub would be a security risk.

For production deployment, secrets should be stored using platform-specific secret managers such as:

- GitHub Actions Secrets
- Streamlit Secrets
- AWS Secrets Manager
- Azure Key Vault
- Google Secret Manager

---

## Limitations

This project is designed as a placement-ready MLOps project and uses free-tier tools wherever possible. Some limitations still exist.

### 1. Dataset Size

The dataset is small, so model performance may vary slightly depending on train-test split and feature engineering choices.

### 2. Public Dataset

The model is trained on a public insurance dataset. Therefore, predictions should be treated as demo estimates, not real insurance pricing decisions.

### 3. Streamlit UI Uses Local Model File

The deployed Streamlit app loads `saved_models/model.pkl` directly from the repository. This is acceptable for a demo project, but a production system should use a proper model registry or cloud storage.

### 4. FastAPI Backend Not Publicly Deployed

FastAPI is fully implemented, tested locally, and Dockerized, but it is not deployed as a separate public backend in this version.

### 5. Data Drift Uses Simulated Production Data

The project includes real train/test drift detection and artificial drift simulation. In real production, current data would come from live prediction logs or a production database.

### 6. No Automated Retraining Yet

The training pipeline can be triggered manually, but automatic retraining based on drift detection or new data arrival is planned as a future improvement.

### 7. No DVC in Current Version

DVC was not added because the dataset is small and MongoDB Atlas is already used as the central data source. DVC can be added in future versions for dataset and pipeline versioning.

### 8. SHAP Is Local Only

SHAP explainability is implemented as a local demo. It is not part of the deployed Streamlit app, FastAPI Docker image, or main CI pipeline.

This is intentional because the deployed app should remain lightweight and fast.

---

## Conclusion

This project demonstrates an end-to-end MLOps workflow for a real-world regression problem.

It covers the complete lifecycle:

```text
Data Source → Data Ingestion → Data Validation → Data Drift Monitoring
→ Data Transformation → Model Training → Experiment Tracking
→ Model Evaluation → Model Pushing → Prediction API → UI Deployment
→ Docker → CI → Local Explainability
```

The main goal of this project was not only to train a machine learning model, but to build a system that reflects how machine learning projects are structured in real business environments.

Key production-style practices implemented:

- database-driven ingestion using MongoDB Atlas
- modular pipeline components
- artifacts for stage-to-stage traceability
- schema-based data validation
- experiment tracking with MLflow
- data drift monitoring with Evidently AI
- model selection based on both performance and simplicity
- local SHAP explainability for model interpretation
- FastAPI prediction service
- Streamlit public deployment
- Dockerized API
- GitHub Actions CI pipeline

This project helped me understand how machine learning moves beyond notebooks into production-ready systems.

---

## Author

**Soha Ghodeswar**

- GitHub: [sohahere](https://github.com/sohahere)
- Live App: [Insurance Premium Prediction App](https://insurance-premium-prediction-mlops-awtpzbqmlh6zvt2htqdb4u.streamlit.app/)

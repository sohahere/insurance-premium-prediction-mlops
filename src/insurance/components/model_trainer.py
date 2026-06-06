import sys
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

from insurance.entity.config_entity import ModelTrainerConfig
from insurance.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from insurance.entity.estimator import InsuranceModel
from insurance.exception import InsuranceException
from insurance.logger import logging
from insurance.utils.main_utils import load_object, save_object, write_yaml_file


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_config = model_trainer_config

        except Exception as e:
            raise InsuranceException(e, sys)

    def evaluate_model(self, y_true, y_pred) -> dict:
        try:
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)

            return {
                "mae": float(mae),
                "rmse": float(rmse),
                "r2_score": float(r2),
            }

        except Exception as e:
            raise InsuranceException(e, sys)

    def get_models_and_params(self):
        try:
            models = {
                "LinearRegression": LinearRegression(),
                "Lasso": Lasso(random_state=42, max_iter=10000),
                "Ridge": Ridge(random_state=42),
                "RandomForest": RandomForestRegressor(random_state=42),
                "GradientBoosting": GradientBoostingRegressor(random_state=42),
            }

            params = {
                "LinearRegression": {},
                "Lasso": {
                    "alpha": [0.1, 1.0, 3.9543, 5.0, 10.0],
                },
                "Ridge": {
                    "alpha": [0.1, 1.0, 5.0, 10.0],
                },
                "RandomForest": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [None, 5, 10, 15],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                },
                "GradientBoosting": {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [2, 3, 4],
                    "subsample": [0.8, 1.0],
                },
            }

            if XGBRegressor is not None:
                models["XGBoost"] = XGBRegressor(
                    random_state=42,
                    objective="reg:squarederror",
                )

                params["XGBoost"] = {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [2, 3, 4],
                    "subsample": [0.8, 1.0],
                    "colsample_bytree": [0.8, 1.0],
                }

            return models, params

        except Exception as e:
            raise InsuranceException(e, sys)

    def tune_model(self, model_name, model, param_grid, x_train, y_train):
        try:
            if not param_grid:
                model.fit(x_train, y_train)
                return model, model.get_params()

            random_search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=10,
                scoring="r2",
                cv=3,
                verbose=1,
                random_state=42,
                n_jobs=-1,
            )

            random_search.fit(x_train, y_train)

            best_model = random_search.best_estimator_
            best_params = random_search.best_params_

            logging.info(f"{model_name} best params: {best_params}")

            return best_model, best_params

        except Exception as e:
            raise InsuranceException(e, sys)

    def select_best_model_smartly(
        self,
        comparison_report: dict,
        trained_models: dict,
    ):
        try:
            top_model_name = max(
                comparison_report,
                key=lambda model_name: comparison_report[model_name]["test_metrics"]["r2_score"],
            )

            top_score = comparison_report[top_model_name]["test_metrics"]["r2_score"]

            simplicity_order = [
                               "Lasso",
                              "Ridge",
                               "LinearRegression",
                              "GradientBoosting",
                              "RandomForest",
                               "XGBoost",
                               ]

            eligible_models = []

            for model_name in simplicity_order:
                if model_name in comparison_report:
                    model_score = comparison_report[model_name]["test_metrics"]["r2_score"]

                    score_difference = top_score - model_score

                    if score_difference <= self.model_trainer_config.model_selection_threshold:
                        eligible_models.append(model_name)

            selected_model_name = eligible_models[0]

            selection_reason = (
                f"Top model by R2 was {top_model_name} with R2={top_score}. "
                f"Selected {selected_model_name} because it was within "
                f"{self.model_trainer_config.model_selection_threshold} R2 of the top model "
                f"and is simpler/more interpretable."
            )

            selected_model = trained_models[selected_model_name]
            selected_model_info = comparison_report[selected_model_name]

            logging.info(selection_reason)

            return (
                selected_model_name,
                selected_model,
                selected_model_info,
                selection_reason,
            )

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            logging.info("Model trainer started.")

            train_arr = np.load(
                self.data_transformation_artifact.transformed_train_file_path
            )

            test_arr = np.load(
                self.data_transformation_artifact.transformed_test_file_path
            )

            x_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            x_test, y_test = test_arr[:, :-1], test_arr[:, -1]

            preprocessing_object = load_object(
                self.data_transformation_artifact.transformed_object_file_path
            )

            mlflow.set_experiment("Insurance Premium Prediction")

            models, params = self.get_models_and_params()

            comparison_report = {}
            trained_models = {}

            for model_name, model in models.items():
                with mlflow.start_run(run_name=model_name):
                    logging.info(f"Training and tuning model: {model_name}")

                    tuned_model, tuned_params = self.tune_model(
                        model_name=model_name,
                        model=model,
                        param_grid=params[model_name],
                        x_train=x_train,
                        y_train=y_train,
                    )

                    trained_models[model_name] = tuned_model

                    y_train_pred = tuned_model.predict(x_train)
                    y_test_pred = tuned_model.predict(x_test)

                    train_metrics = self.evaluate_model(y_train, y_train_pred)
                    test_metrics = self.evaluate_model(y_test, y_test_pred)

                    comparison_report[model_name] = {
                        "best_params": tuned_params,
                        "train_metrics": train_metrics,
                        "test_metrics": test_metrics,
                    }

                    mlflow.log_param("model_name", model_name)

                    for param_name, param_value in tuned_params.items():
                        mlflow.log_param(param_name, str(param_value))

                    mlflow.log_metric("train_mae", train_metrics["mae"])
                    mlflow.log_metric("train_rmse", train_metrics["rmse"])
                    mlflow.log_metric("train_r2_score", train_metrics["r2_score"])

                    mlflow.log_metric("test_mae", test_metrics["mae"])
                    mlflow.log_metric("test_rmse", test_metrics["rmse"])
                    mlflow.log_metric("test_r2_score", test_metrics["r2_score"])

                    mlflow.sklearn.log_model(
                        sk_model=tuned_model,
                        name="model",
                    )

                    logging.info(f"{model_name} train metrics: {train_metrics}")
                    logging.info(f"{model_name} test metrics: {test_metrics}")

            (
                best_model_name,
                best_model,
                best_model_info,
                selection_reason,
            ) = self.select_best_model_smartly(
                comparison_report=comparison_report,
                trained_models=trained_models,
            )

            best_train_metrics = best_model_info["train_metrics"]
            best_test_metrics = best_model_info["test_metrics"]
            best_params = best_model_info["best_params"]
            best_test_score = best_test_metrics["r2_score"]

            if best_test_score < self.model_trainer_config.expected_score:
                raise Exception(
                    f"Best model score {best_test_score} is less than expected "
                    f"score {self.model_trainer_config.expected_score}"
                )

            comparison_report["selected_model"] = best_model_name
            comparison_report["selection_reason"] = selection_reason

            write_yaml_file(
                file_path=self.model_trainer_config.model_comparison_report_file_path,
                content=comparison_report,
                replace=True,
            )

            insurance_model = InsuranceModel(
                preprocessing_object=preprocessing_object,
                trained_model_object=best_model,
            )

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=insurance_model,
            )

            logging.info(f"Best model selected: {best_model_name}")
            logging.info(f"Best model params: {best_params}")
            logging.info(f"Best model test R2 score: {best_test_score}")
            logging.info(
                f"Final trained model saved at: "
                f"{self.model_trainer_config.trained_model_file_path}"
            )

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                train_metric_artifact=best_train_metrics,
                test_metric_artifact=best_test_metrics,
            )

            return model_trainer_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
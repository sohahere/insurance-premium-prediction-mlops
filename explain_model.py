import os
import sys
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from insurance.exception import InsuranceException
from insurance.utils.main_utils import load_object


MODEL_PATH = "saved_models/model.pkl"
TEST_DATA_PATH = r"artifacts\06_07_2026_13_04_42\data_validation\validated\test.csv"
OUTPUT_PATH = "assets/shap_summary.png"
TARGET_COLUMN = "charges"


def main():
    try:
        os.makedirs("assets", exist_ok=True)

        model = load_object(MODEL_PATH)

        test_df = pd.read_csv(TEST_DATA_PATH)

        x_test = test_df.drop(columns=[TARGET_COLUMN], axis=1)

        # Apply same feature engineering used during prediction
        engineered_df = model.create_engineered_features(x_test)

        # Transform features using saved preprocessor
        transformed_features = model.preprocessing_object.transform(engineered_df)

        # Get transformed feature names
        feature_names = model.preprocessing_object.get_feature_names_out()

        transformed_df = pd.DataFrame(
            transformed_features,
            columns=feature_names,
        )

        trained_model = model.trained_model_object

        # For Lasso/linear models, SHAP LinearExplainer works well
        explainer = shap.Explainer(trained_model, transformed_df)

        shap_values = explainer(transformed_df)

        plt.figure()
        shap.summary_plot(
            shap_values,
            transformed_df,
            show=False,
            max_display=15,
        )

        plt.tight_layout()
        plt.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=300)

        print(f"SHAP summary plot saved at: {OUTPUT_PATH}")

    except Exception as e:
        raise InsuranceException(e, sys)


if __name__ == "__main__":
    main()
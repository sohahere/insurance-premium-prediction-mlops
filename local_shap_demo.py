import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

from insurance.utils.main_utils import load_object


MODEL_PATH = "saved_models/model.pkl"
TARGET_COLUMN = "charges"


def find_latest_train_file():
    """
    Finds the latest train.csv file from artifacts.
    This is used as SHAP background/reference data.
    """

    possible_patterns = [
        "artifacts/**/data_validation/validated/train.csv",
        "artifacts/**/data_ingestion/ingested/train.csv",
        "artifacts/**/ingested/train.csv",
    ]

    files = []

    for pattern in possible_patterns:
        files.extend(glob.glob(pattern, recursive=True))

    if not files:
        return None

    latest_file = max(files, key=os.path.getmtime)
    return latest_file


def calculate_bmi(height_cm, weight_kg):
    """
    Calculates BMI from height and weight.
    """

    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    return round(bmi, 2)


def prepare_transformed_data(model, raw_df):
    """
    Applies the same feature engineering and preprocessing used during training.
    This prevents training-serving skew.
    """

    engineered_df = model.create_engineered_features(raw_df)

    transformed = model.preprocessing_object.transform(engineered_df)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = model.preprocessing_object.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names
    )

    return transformed_df


def make_feature_readable(feature_name):
    """
    Converts technical transformed feature names into simple user-friendly names.
    """

    feature_name = str(feature_name).lower()

    if "smoker_yes" in feature_name:
        return "Smoker status"
    if "smoker_no" in feature_name:
        return "Non-smoker status"
    if "smoker_obese_interaction" in feature_name:
        return "Smoker and obesity combined risk"
    if "is_obese" in feature_name:
        return "Obesity indicator"
    if "bmi_category" in feature_name:
        return "BMI category"
    if "bmi" in feature_name:
        return "BMI"
    if "age_group" in feature_name:
        return "Age group"
    if "age" in feature_name:
        return "Age"
    if "children" in feature_name:
        return "Number of children"
    if "sex_male" in feature_name:
        return "Male gender"
    if "sex_female" in feature_name:
        return "Female gender"
    if "region" in feature_name:
        return "Region"

    readable_name = (
        feature_name
        .replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
        .title()
    )

    return readable_name


def get_user_friendly_reason(feature_name, shap_impact):
    """
    Creates one simple sentence explaining whether a feature increased or reduced prediction.
    """

    readable_feature = make_feature_readable(feature_name)

    if shap_impact > 0:
        direction = "increased"
        icon = "⬆️"
        sentence = f"{icon} **{readable_feature}** increased the predicted charge."
    else:
        direction = "reduced"
        icon = "⬇️"
        sentence = f"{icon} **{readable_feature}** reduced the predicted charge."

    return sentence


def generate_simple_summary(impact_df, prediction, bmi, age, smoker):
    """
    Generates simple natural-language explanation for non-technical users.
    """

    increasing = impact_df[impact_df["SHAP Impact"] > 0].head(3)
    decreasing = impact_df[impact_df["SHAP Impact"] < 0].head(3)

    summary_lines = []

    summary_lines.append(
        f"The model predicted an estimated insurance charge of **${prediction:,.2f}**."
    )

    summary_lines.append(
        f"The calculated BMI for this user is **{bmi}**."
    )

    summary_lines.append("")

    if not increasing.empty:
        summary_lines.append("**Main factors that increased the prediction:**")
        for _, row in increasing.iterrows():
            readable_feature = make_feature_readable(row["Feature"])
            summary_lines.append(
                f"- {readable_feature} pushed the predicted charge higher."
            )

    summary_lines.append("")

    if not decreasing.empty:
        summary_lines.append("**Main factors that reduced the prediction:**")
        for _, row in decreasing.iterrows():
            readable_feature = make_feature_readable(row["Feature"])
            summary_lines.append(
                f"- {readable_feature} helped reduce the predicted charge."
            )

    summary_lines.append("")

    if smoker == "yes":
        summary_lines.append(
            "Since the user is a smoker, the model may treat this as a high-risk factor."
        )
    else:
        summary_lines.append(
            "Since the user is not a smoker, the model may treat this as a lower-risk factor."
        )

    if age < 35:
        summary_lines.append(
            "The user is relatively young, which can keep the predicted charge lower."
        )
    elif age >= 55:
        summary_lines.append(
            "The user is older, which can increase the predicted charge."
        )

    if bmi >= 30:
        summary_lines.append(
            "The BMI is in the obese range, which can increase the predicted charge."
        )
    elif bmi >= 25:
        summary_lines.append(
            "The BMI is in the overweight range, which may slightly increase the predicted charge."
        )
    else:
        summary_lines.append(
            "The BMI is in a healthier range, which may help keep the predicted charge lower."
        )

    return "\n".join(summary_lines)


def create_impact_dataframe(input_transformed, shap_values):
    """
    Creates a sorted dataframe of SHAP feature impacts.
    """

    impact_df = pd.DataFrame(
        {
            "Feature": input_transformed.columns,
            "SHAP Impact": shap_values.values[0],
        }
    )

    impact_df["Absolute Impact"] = impact_df["SHAP Impact"].abs()

    impact_df = impact_df.sort_values(
        by="Absolute Impact",
        ascending=False
    )

    impact_df["Simple Feature Name"] = impact_df["Feature"].apply(make_feature_readable)

    return impact_df


def main():
    st.set_page_config(
        page_title="Insurance Premium SHAP Explanation",
        page_icon="📊",
        layout="wide"
    )

    st.title("Insurance Premium Prediction — Local SHAP Explanation")

    st.write(
        "This local app explains why the model predicts a particular insurance charge. "
        "It is separate from the deployed Streamlit app so that the public app remains fast and lightweight."
    )

    st.warning(
        "This is a local explainability demo. The deployed app only shows fast predictions."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found at `{MODEL_PATH}`. "
            "Please make sure `saved_models/model.pkl` exists."
        )
        st.stop()

    model = load_object(MODEL_PATH)

    train_file = find_latest_train_file()

    if train_file is None:
        st.error(
            "Training artifact not found. Please run the training pipeline first "
            "so that train.csv exists inside the artifacts folder."
        )
        st.stop()

    train_df = pd.read_csv(train_file)

    if TARGET_COLUMN in train_df.columns:
        background_raw = train_df.drop(columns=[TARGET_COLUMN])
    else:
        background_raw = train_df.copy()

    background_raw = background_raw.sample(
        min(100, len(background_raw)),
        random_state=42
    )

    background_transformed = prepare_transformed_data(model, background_raw)

    st.sidebar.header("Enter Customer Details")

    age = st.sidebar.slider("Age", 18, 70, 29)

    sex = st.sidebar.selectbox(
        "Sex",
        ["female", "male"]
    )

    height_cm = st.sidebar.number_input(
        "Height (cm)",
        min_value=120.0,
        max_value=220.0,
        value=165.0,
        step=1.0
    )

    weight_kg = st.sidebar.number_input(
        "Weight (kg)",
        min_value=30.0,
        max_value=200.0,
        value=75.0,
        step=1.0
    )

    children = st.sidebar.slider("Children", 0, 5, 1)

    smoker = st.sidebar.selectbox(
        "Smoker",
        ["no", "yes"]
    )

    region = st.sidebar.selectbox(
        "Region",
        ["southeast", "southwest", "northeast", "northwest"]
    )

    bmi = calculate_bmi(height_cm, weight_kg)

    input_df = pd.DataFrame(
        {
            "age": [age],
            "sex": [sex],
            "bmi": [bmi],
            "children": [children],
            "smoker": [smoker],
            "region": [region],
        }
    )

    prediction = model.predict(input_df)[0]

    st.subheader("User Input")

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(input_df, use_container_width=True)

    with col2:
        st.metric("Calculated BMI", bmi)
        st.metric("Predicted Insurance Charges", f"${prediction:,.2f}")

    input_transformed = prepare_transformed_data(model, input_df)

    explainer = shap.Explainer(
        model.trained_model_object,
        background_transformed
    )

    shap_values = explainer(input_transformed)

    impact_df = create_impact_dataframe(input_transformed, shap_values)

    top_impact_df = impact_df.head(10)

    st.subheader("Simple Explanation for User")

    simple_summary = generate_simple_summary(
        impact_df=top_impact_df,
        prediction=prediction,
        bmi=bmi,
        age=age,
        smoker=smoker
    )

    st.info(simple_summary)

    st.subheader("Top Reasons Behind This Prediction")

    top_5 = top_impact_df.head(5)

    for _, row in top_5.iterrows():
        reason = get_user_friendly_reason(
            row["Feature"],
            row["SHAP Impact"]
        )

        st.write(reason)

    st.caption(
        "Positive factors increase the predicted charge. "
        "Negative factors reduce the predicted charge."
    )

    with st.expander("Show technical SHAP details"):
        st.write(
            "This section is mainly for technical users. "
            "SHAP values show how much each transformed feature pushed the prediction up or down."
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        shap.plots.waterfall(
            shap_values[0],
            max_display=12,
            show=False
        )

        st.pyplot(fig)

        technical_df = top_impact_df[
            ["Simple Feature Name", "Feature", "SHAP Impact"]
        ].copy()

        st.dataframe(
            technical_df,
            use_container_width=True
        )

    st.caption(
        "This explanation is generated locally using SHAP. "
        "The deployed Streamlit app is kept lightweight and only shows the final prediction."
    )


if __name__ == "__main__":
    main()
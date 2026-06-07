import streamlit as st

from insurance.pipeline.prediction_pipeline import CustomData, PredictionPipeline


st.set_page_config(
    page_title="Insurance Premium Prediction",
    page_icon="💰",
    layout="centered",
)


st.title("Insurance Premium Prediction")
st.write("Enter customer details below to estimate medical insurance charges.")


age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=29,
)

sex = st.selectbox(
    "Sex",
    options=["female", "male"],
)

height_cm = st.number_input(
    "Height (cm)",
    min_value=50.0,
    max_value=250.0,
    value=165.0,
)

weight_kg = st.number_input(
    "Weight (kg)",
    min_value=10.0,
    max_value=250.0,
    value=75.0,
)

bmi = weight_kg / ((height_cm / 100) ** 2)

st.info(f"Calculated BMI: {bmi:.2f}")

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=1,
)

smoker = st.selectbox(
    "Smoker",
    options=["no", "yes"],
)

region = st.selectbox(
    "Region",
    options=["southeast", "southwest", "northeast", "northwest"],
)


if st.button("Predict Insurance Charges"):
    try:
        custom_data = CustomData(
            age=age,
            sex=sex,
            bmi=bmi,
            children=children,
            smoker=smoker,
            region=region,
        )

        input_df = custom_data.get_data_as_dataframe()

        prediction_pipeline = PredictionPipeline()
        prediction = prediction_pipeline.predict(input_df)

        predicted_value = round(float(prediction[0]), 2)

        st.success(f"Estimated Insurance Charges: ${predicted_value:,.2f}")

        st.caption(
            "Note: Prediction is based on the public insurance dataset charges scale."
        )

        with st.expander("View model input data"):
            st.dataframe(input_df)

    except Exception as e:
        st.error(f"Something went wrong: {e}")
from insurance.pipeline.prediction_pipeline import CustomData, PredictionPipeline


custom_data = CustomData(
    age=29,
    sex="female",
    bmi=27.5,
    children=1,
    smoker="no",
    region="southeast",
)

input_df = custom_data.get_data_as_dataframe()

prediction_pipeline = PredictionPipeline()
prediction = prediction_pipeline.predict(input_df)

print("Input Data:")
print(input_df)

print("Predicted insurance charges:", round(prediction[0], 2))
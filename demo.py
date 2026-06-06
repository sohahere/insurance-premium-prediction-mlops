from insurance.pipeline.training_pipeline import TrainingPipeline


if __name__ == "__main__":
    training_pipeline = TrainingPipeline()
    model_pusher_artifact = training_pipeline.run_pipeline()

    print(model_pusher_artifact)
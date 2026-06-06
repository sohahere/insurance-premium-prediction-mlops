import os
import sys
import shutil

from insurance.entity.config_entity import ModelPusherConfig
from insurance.entity.artifact_entity import (
    ModelEvaluationArtifact,
    ModelPusherArtifact,
)
from insurance.exception import InsuranceException
from insurance.logger import logging


class ModelPusher:
    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ):
        try:
            self.model_evaluation_artifact = model_evaluation_artifact
            self.model_pusher_config = model_pusher_config

        except Exception as e:
            raise InsuranceException(e, sys)

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        try:
            logging.info("Model pusher started.")

            if not self.model_evaluation_artifact.is_model_accepted:
                raise Exception("Model is not accepted. Cannot push model.")

            os.makedirs(
                os.path.dirname(self.model_pusher_config.saved_model_path),
                exist_ok=True,
            )

            os.makedirs(
                os.path.dirname(self.model_pusher_config.pushed_model_path),
                exist_ok=True,
            )

            shutil.copy(
                self.model_evaluation_artifact.trained_model_path,
                self.model_pusher_config.saved_model_path,
            )

            shutil.copy(
                self.model_evaluation_artifact.trained_model_path,
                self.model_pusher_config.pushed_model_path,
            )

            model_pusher_artifact = ModelPusherArtifact(
                saved_model_path=self.model_pusher_config.saved_model_path,
                pushed_model_path=self.model_pusher_config.pushed_model_path,
            )

            logging.info(f"Model pushed successfully: {model_pusher_artifact}")

            return model_pusher_artifact

        except Exception as e:
            raise InsuranceException(e, sys)
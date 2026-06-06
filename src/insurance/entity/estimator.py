import sys

from insurance.exception import InsuranceException


class InsuranceModel:
    def __init__(self, preprocessing_object, trained_model_object):
        try:
            self.preprocessing_object = preprocessing_object
            self.trained_model_object = trained_model_object

        except Exception as e:
            raise InsuranceException(e, sys)

    def predict(self, dataframe):
        try:
            transformed_features = self.preprocessing_object.transform(dataframe)
            prediction = self.trained_model_object.predict(transformed_features)

            return prediction

        except Exception as e:
            raise InsuranceException(e, sys)
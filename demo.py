import sys
from insurance.logger import logging
from insurance.exception import InsuranceException


try:
    logging.info("Exception test started.")

    a = 1 / 0

except Exception as e:
    logging.error("Division by zero error occurred.")
    raise InsuranceException(e, sys)
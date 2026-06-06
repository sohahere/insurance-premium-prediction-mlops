from setuptools import setup, find_packages

setup(
    name="insurance-prediction-mlops",
    version="0.0.1",
    author="Soha Ghodeswar",
    author_email="twelthgraders@gmail.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
)
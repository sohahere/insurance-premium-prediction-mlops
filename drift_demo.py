import os

from insurance.components.drift_simulation import DriftSimulation


REFERENCE_DATA_PATH = r"artifacts\06_07_2026_13_04_42\data_validation\validated\train.csv"
CURRENT_DATA_PATH = r"artifacts\06_07_2026_13_04_42\data_validation\validated\test.csv"
OUTPUT_DIR = os.path.join("artifacts", "drift_simulation")


if __name__ == "__main__":
    drift_simulation = DriftSimulation(
        reference_data_path=REFERENCE_DATA_PATH,
        current_data_path=CURRENT_DATA_PATH,
        output_dir=OUTPUT_DIR,
    )

    drift_report_path = drift_simulation.run()

    print("Artificial drift report generated at:")
    print(drift_report_path)
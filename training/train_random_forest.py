from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from common import run_cli


MODEL_FILE = Path(__file__).resolve().parent / "random_forest.joblib"
ALGORITHM_NAME = "Random Forest"


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    )


if __name__ == "__main__":
    run_cli(ALGORITHM_NAME, MODEL_FILE, build_model)

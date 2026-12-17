from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import run_cli


MODEL_FILE = Path(__file__).resolve().parent / "knn.joblib"
ALGORITHM_NAME = "k-NN (k=5)"


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
        ),
    )


if __name__ == "__main__":
    run_cli(ALGORITHM_NAME, MODEL_FILE, build_model)

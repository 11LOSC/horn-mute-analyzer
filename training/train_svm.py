from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import run_cli


MODEL_FILE = Path(__file__).resolve().parent / "svm_rbf.joblib"
ALGORITHM_NAME = "RBF SVM"


def build_model():
    return make_pipeline(
        CalibratedClassifierCV(
            estimator=make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
            cv=5,
            ensemble=False,
        ),
    )


if __name__ == "__main__":
    run_cli(ALGORITHM_NAME, MODEL_FILE, build_model)

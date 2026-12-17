import argparse
from pathlib import Path

import joblib
import pandas as pd

from common import (
    MODEL_FEATURE_COLUMNS,
    TRAINING_DIR,
    load_recordings,
    split_recordings,
)


DISPLAY_COLUMNS = [
    "recording_id",
    "actual",
    "predicted",
    "prediction_confidence",
    "fundamental_hz_mean",
    "fundamental_hz_std",
    "rms_mean",
    "rms_std",
]


def find_model_files(model_argument):
    if model_argument.lower() == "all":
        model_files = sorted(TRAINING_DIR.glob("*.joblib"))
        if not model_files:
            raise FileNotFoundError(
                f"No trained model files found in {TRAINING_DIR}"
            )
        return model_files

    model_file = Path(model_argument)
    if not model_file.is_absolute():
        model_file = Path.cwd() / model_file
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    return [model_file]


def analyze_model(model_file, evaluation, classes):
    artifact = joblib.load(model_file)
    required_keys = {"algorithm", "model", "feature_columns", "classes"}
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
        raise ValueError(f"Unsupported model artifact: {model_file}")
    if artifact["feature_columns"] != MODEL_FEATURE_COLUMNS:
        raise ValueError(f"Model features do not match the dataset: {model_file}")
    if set(artifact["classes"]) != set(classes):
        raise ValueError(f"Model classes do not match the dataset: {model_file}")

    model = artifact["model"]
    probabilities = model.predict_proba(evaluation[MODEL_FEATURE_COLUMNS])
    predictions = model.predict(evaluation[MODEL_FEATURE_COLUMNS])
    model_classes = artifact["classes"]

    report = evaluation.reset_index().rename(columns={"label": "actual"})
    report["predicted"] = predictions
    report["correct"] = report["actual"] == report["predicted"]
    report["prediction_confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(model_classes):
        report[f"probability_{label}"] = probabilities[:, index]

    confusion = pd.crosstab(
        report["actual"],
        report["predicted"],
        rownames=["actual"],
        colnames=["predicted"],
    ).reindex(index=classes, columns=classes, fill_value=0)

    transitions = (
        report.groupby(["actual", "predicted"], sort=False)
        .agg(
            recordings=("recording_id", "size"),
            mean_pitch_hz=("fundamental_hz_mean", "mean"),
            median_pitch_hz=("fundamental_hz_mean", "median"),
            mean_pitch_spread_hz=("fundamental_hz_std", "mean"),
            mean_rms=("rms_mean", "mean"),
            median_rms=("rms_mean", "median"),
        )
        .reset_index()
    )

    print(f"\n=== {artifact['algorithm']} ({model_file.name}) ===")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion)
    print("\nFeature patterns by actual -> predicted class:")
    print(transitions.round(3).to_string(index=False))

    errors = report.loc[~report["correct"]]
    print(f"\nIncorrect recordings: {len(errors)} / {len(report)}")
    if errors.empty:
        print("No misclassifications.")
    else:
        print("Misclassified recordings (pitch is mean fundamental in Hz):")
        print(
            errors[DISPLAY_COLUMNS].round(3).to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Inspect patterns in held-out classifier predictions."
    )
    parser.add_argument(
        "--model",
        default="all",
        help=(
            "model artifact path, or 'all' to analyze every *.joblib file "
            "in training/ (default: all)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="optional CSV path for one model's held-out predictions",
    )
    arguments = parser.parse_args()

    model_files = find_model_files(arguments.model)
    if arguments.output is not None and len(model_files) != 1:
        raise ValueError("--output requires selecting exactly one model.")

    recordings = load_recordings()
    _, evaluation, classes = split_recordings(recordings)
    reports = [
        analyze_model(model_file, evaluation, classes)
        for model_file in model_files
    ]

    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        reports[0].to_csv(arguments.output, index=False)
        print(f"\nPrediction details saved to {arguments.output}")


if __name__ == "__main__":
    main()

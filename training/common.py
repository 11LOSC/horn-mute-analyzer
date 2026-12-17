import argparse
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parent
DATASET_FILE = PROJECT_ROOT / "data" / "dataset.csv"
RECORDINGS_PER_CLASS = 50
FEATURE_COLUMNS = [
    "fundamental_hz",
    "rms",
    *[f"harmonic_{index}_db" for index in range(1, 11)],
]
MODEL_FEATURE_COLUMNS = [
    f"{feature}_{statistic}"
    for feature in FEATURE_COLUMNS
    for statistic in ("mean", "std")
]
REQUIRED_COLUMNS = {
    "recording_id",
    "label",
    "segment",
    *FEATURE_COLUMNS,
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processing.audio_processing import (  # noqa: E402
    extract_features,
    load_audio,
    split_audio,
)


def load_recordings(dataset_file=DATASET_FILE):
    """Load segment features and aggregate them into one row per recording."""
    if not dataset_file.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_file}")

    segments = pd.read_csv(
        dataset_file,
        encoding="utf-8-sig",
        dtype={"recording_id": str, "label": str},
    )
    missing_columns = REQUIRED_COLUMNS - set(segments.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if segments.empty:
        raise ValueError(f"Dataset contains no rows: {dataset_file}")
    if segments["recording_id"].isna().any() or segments["label"].isna().any():
        raise ValueError("Dataset contains a row without an ID or label.")

    segments["recording_id"] = segments["recording_id"].str.strip()
    segments["label"] = segments["label"].str.strip()
    if (segments["recording_id"] == "").any() or (segments["label"] == "").any():
        raise ValueError("Dataset contains a blank ID or label.")

    labels_per_recording = segments.groupby(
        "recording_id", sort=False
    )["label"].nunique()
    inconsistent_ids = labels_per_recording[labels_per_recording != 1].index
    if len(inconsistent_ids):
        raise ValueError(
            "Recordings have inconsistent labels: "
            + ", ".join(inconsistent_ids[:5])
        )

    for column in FEATURE_COLUMNS:
        original_values = segments[column]
        numeric_values = pd.to_numeric(original_values, errors="coerce")
        invalid_values = (
            original_values.notna()
            & original_values.astype(str).str.strip().ne("")
            & numeric_values.isna()
        )
        if invalid_values.any():
            raise ValueError(f"Dataset has non-numeric values in {column}.")
        segments[column] = numeric_values

    features = segments.groupby("recording_id", sort=False)[
        FEATURE_COLUMNS
    ].agg(["mean", "std"])
    features.columns = [
        f"{feature}_{statistic}"
        for feature, statistic in features.columns
    ]
    features["label"] = segments.groupby(
        "recording_id", sort=False
    )["label"].first()
    return features


def split_recordings(recordings):
    """Use the first 50 recordings of each class for training."""
    classes = list(recordings["label"].drop_duplicates())
    if len(classes) != 3:
        raise ValueError(
            f"Expected exactly 3 sound variants, found {len(classes)}: "
            + ", ".join(classes)
        )

    counts = recordings["label"].value_counts()
    too_small = counts[counts <= RECORDINGS_PER_CLASS]
    if not too_small.empty:
        details = ", ".join(
            f"{label}: {count}" for label, count in too_small.items()
        )
        raise ValueError(
            "Each variant needs more than 50 recordings so the rest can be "
            f"evaluated. Found {details}."
        )

    training_mask = (
        recordings.groupby("label", sort=False).cumcount()
        < RECORDINGS_PER_CLASS
    )
    training = recordings.loc[training_mask]
    evaluation = recordings.loc[~training_mask]
    return training, evaluation, classes


def train_and_evaluate(model, algorithm_name, model_file):
    recordings = load_recordings()
    training, evaluation, classes = split_recordings(recordings)

    start_time = time.perf_counter()
    model.fit(training[MODEL_FEATURE_COLUMNS], training["label"])
    training_runtime = time.perf_counter() - start_time

    predictions = model.predict(evaluation[MODEL_FEATURE_COLUMNS])
    print(f"Algorithm: {algorithm_name}")
    print(f"Training recordings: {len(training)}")
    print(f"Evaluation recordings: {len(evaluation)}")
    print("\nTraining recordings per variant:")
    print(training["label"].value_counts().reindex(classes, fill_value=0))
    print("\nEvaluation recordings per variant:")
    print(evaluation["label"].value_counts().reindex(classes, fill_value=0))
    print(f"\nTraining runtime: {training_runtime:.3f} seconds")
    print(f"Accuracy: {accuracy_score(evaluation['label'], predictions):.3f}")
    print("\nClassification report:")
    print(
        classification_report(
            evaluation["label"],
            predictions,
            labels=classes,
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(evaluation["label"], predictions, labels=classes))
    print(f"Class order: {', '.join(classes)}")

    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "algorithm": algorithm_name,
            "model": model,
            "feature_columns": MODEL_FEATURE_COLUMNS,
            "classes": model[-1].classes_.tolist(),
        },
        model_file,
    )
    print(f"\nSaved model: {model_file}")


def summarize_audio(audio_path):
    audio_data, sample_rate = load_audio(audio_path)
    segment_features = []

    for segment in split_audio(audio_data):
        try:
            segment_features.append(extract_features(segment, sample_rate))
        except ValueError as error:
            if str(error) != "Grundschwingung nicht gefunden.":
                raise
            segment_features.append(
                {feature: np.nan for feature in FEATURE_COLUMNS}
            )

    segments = pd.DataFrame(segment_features, columns=FEATURE_COLUMNS)
    summary = {}
    for feature in FEATURE_COLUMNS:
        summary[f"{feature}_mean"] = segments[feature].mean()
        summary[f"{feature}_std"] = segments[feature].std()
    return pd.DataFrame([summary], columns=MODEL_FEATURE_COLUMNS)


def predict_audio(audio_path, model_file):
    if not model_file.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_file}. "
            "Run the matching training script first."
        )

    artifact = joblib.load(model_file)
    if artifact["feature_columns"] != MODEL_FEATURE_COLUMNS:
        raise ValueError(f"Model features do not match: {model_file}")

    features = summarize_audio(audio_path)
    model = artifact["model"]
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    print(f"Algorithm: {artifact['algorithm']}")
    print(f"Predicted variant: {prediction}")
    print("Class probabilities:")
    for label, probability in zip(artifact["classes"], probabilities):
        print(f"  {label}: {probability:.1%}")


def run_cli(algorithm_name, model_file, build_model):
    parser = argparse.ArgumentParser(
        description=f"Train and evaluate the {algorithm_name} classifier."
    )
    parser.add_argument(
        "--predict",
        type=Path,
        metavar="WAV_FILE",
        help="predict the variant of a compatible WAV recording",
    )
    arguments = parser.parse_args()

    if arguments.predict is None:
        train_and_evaluate(build_model(), algorithm_name, model_file)
    else:
        predict_audio(arguments.predict, model_file)

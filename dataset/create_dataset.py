
from pathlib import Path
import csv
import sys

import pandas as pd

# Projektverzeichnis ermitteln
PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
LABELS_FILE = PROJECT_ROOT / "data" / "labels.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "dataset.csv"

# Processing-Modul aus dem Projekt importieren
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processing.audio_processing import (
    extract_features,
    load_audio,
    split_audio,
)


# Erwartete Spalten in labels.csv
REQUIRED_LABEL_COLUMNS = {
    "id",
    "filename",
    "label",
}

# Metadaten, die zusätzlich im Datensatz erhalten bleiben
METADATA_COLUMNS = [
    "timestamp",
    "sample_rate",
    "channels",
    "duration",
]

# Merkmale, die audio_processing.py liefern soll
FEATURE_COLUMNS = [
    "fundamental_hz",
    "rms",
    *[f"harmonic_{i}_db" for i in range(1, 11)],
]

# Spaltenstruktur der fertigen dataset.csv
OUTPUT_COLUMNS = [
    "recording_id",
    "filename",
    "label",
    "segment",
    *METADATA_COLUMNS,
    *FEATURE_COLUMNS,
]


def load_labels():
    """Lädt und überprüft die Zuordnungen aus labels.csv."""

    if not LABELS_FILE.exists():
        raise FileNotFoundError(
            f"Labels-Datei nicht gefunden: {LABELS_FILE}"
        )

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio-Ordner nicht gefunden: {AUDIO_DIR}"
        )

    with LABELS_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("labels.csv ist leer.")

        missing_columns = (
            REQUIRED_LABEL_COLUMNS - set(reader.fieldnames)
        )

        if missing_columns:
            raise ValueError(
                "Fehlende Spalten in labels.csv: "
                + ", ".join(sorted(missing_columns))
            )

        labels = list(reader)

    if not labels:
        raise ValueError(
            "labels.csv enthält noch keine Aufnahmen."
        )

    # IDs und Dateinamen überprüfen
    used_ids = set()
    used_filenames = set()

    for row in labels:
        recording_id = row["id"].strip()
        filename = row["filename"].strip()
        label = row["label"].strip()

        if not recording_id:
            raise ValueError("Eine Aufnahme besitzt keine ID.")

        if not recording_id.isdigit():
            raise ValueError(
                f"Ungültige Aufnahme-ID: {recording_id}"
            )

        if not filename:
            raise ValueError(
                f"Aufnahme {recording_id} besitzt keinen Dateinamen."
            )

        if Path(filename).name != filename:
            raise ValueError(
                f"Ungültiger Dateiname: {filename}"
            )

        if not filename.lower().endswith(".wav"):
            raise ValueError(
                f"Datei ist keine WAV-Datei: {filename}"
            )

        if not label:
            raise ValueError(
                f"Aufnahme {recording_id} besitzt kein Label."
            )

        # Die IDs werden auf sechs Stellen vereinheitlicht.
        normalized_id = recording_id.zfill(6)

        if Path(filename).stem != normalized_id:
            raise ValueError(
                f"ID und Dateiname passen nicht zusammen: "
                f"{recording_id} / {filename}"
            )

        if normalized_id in used_ids:
            raise ValueError(
                f"Doppelte Aufnahme-ID: {normalized_id}"
            )

        if filename in used_filenames:
            raise ValueError(
                f"Dateiname mehrfach vorhanden: {filename}"
            )

        used_ids.add(normalized_id)
        used_filenames.add(filename)

        row["id"] = normalized_id
        row["filename"] = filename
        row["label"] = label

    return sorted(labels, key=lambda row: row["id"])


def create_dataset():
    """Verarbeitet alle Aufnahmen und erstellt dataset.csv."""

    labels = load_labels()

    all_segments = []
    successful_segments = 0
    total_segments = 0

    print("\nStarte Datensatzerstellung ...")
    print(f"Gefundene Aufnahmen: {len(labels)}\n")

    for index, row in enumerate(labels, start=1):

        recording_id = row["id"]
        filename = row["filename"]
        label = row["label"]

        audio_path = AUDIO_DIR / filename

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audiodatei nicht gefunden: {audio_path}"
            )

        print(
            f"[{index}/{len(labels)}] "
            f"Verarbeite {filename} ({label}) ..."
        )

        # Audio laden und die neun Segmente einzeln verarbeiten
        audio_data, sample_rate = load_audio(audio_path)
        segments = split_audio(audio_data)

        if len(segments) != 9:
            raise ValueError(
                f"{filename}: Erwartet wurden 9 Segmente, "
                f"erhalten wurden {len(segments)}."
            )

        for segment_number, segment in enumerate(segments, start=1):
            total_segments += 1

            try:
                segment_features = extract_features(
                    segment,
                    sample_rate
                )
            except ValueError as error:
                if str(error) != "Grundschwingung nicht gefunden.":
                    raise

                print(
                    f"  Segment {segment_number}: "
                    "Grundschwingung nicht gefunden; "
                    "Feature-Werte bleiben leer."
                )
                segment_features = None

            # Prüfen, ob alle erwarteten Merkmale vorhanden sind
            if segment_features is not None:
                missing_features = [
                    feature
                    for feature in FEATURE_COLUMNS
                    if feature not in segment_features
                ]

                if missing_features:
                    raise ValueError(
                        f"{filename}, Segment {segment_number}: "
                        f"Fehlende Merkmale: "
                        f"{', '.join(missing_features)}"
                    )

                successful_segments += 1

            dataset_row = {
                "recording_id": recording_id,
                "filename": filename,
                "label": label,
                "segment": segment_number,
            }

            # Aufnahmemetadaten übernehmen
            for column in METADATA_COLUMNS:
                dataset_row[column] = row.get(column, "")

            # Bei einer fehlenden Grundschwingung bleiben die Feature-Felder leer.
            for feature in FEATURE_COLUMNS:
                dataset_row[feature] = (
                    segment_features[feature]
                    if segment_features is not None
                    else ""
                )

            all_segments.append(dataset_row)

    if not all_segments:
        raise ValueError(
            "Es konnten keine Segmente verarbeitet werden."
        )

    # DataFrame mit festgelegter Spaltenreihenfolge erstellen
    dataset = pd.DataFrame(
        all_segments,
        columns=OUTPUT_COLUMNS
    )

    # Datensatz zunächst temporär schreiben
    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    dataset.to_csv(
        temporary_file,
        index=False,
        encoding="utf-8"
    )

    # Erst nach erfolgreicher Erstellung die bisherige Datei ersetzen
    temporary_file.replace(OUTPUT_FILE)

    print("\nDatensatzerstellung abgeschlossen!")
    print("-----------------------------------")
    print(f"Aufnahmen verarbeitet: {len(labels)}")
    print(f"Segmente erstellt:     {len(dataset)}")
    print(
        f"Segmente erfolgreich verarbeitet: "
        f"{successful_segments}/{total_segments}"
    )
    print(f"Anzahl Merkmale:       {len(FEATURE_COLUMNS)}")
    print(f"Datensatz gespeichert: {OUTPUT_FILE}")

    print("\nVerteilung der Labels:")
    print(dataset.groupby("label")["recording_id"].nunique())

    print("\nVorschau:")
    print(dataset.head())


if __name__ == "__main__":
    create_dataset()

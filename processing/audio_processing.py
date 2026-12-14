
"""
audio_processing.py

Zentrale Audioverarbeitung für horn-mute-analyzer.

Wird von folgenden Modulen verwendet:
- dataset/create_dataset.py
- application/live_classifier.py

Aufgaben:
- WAV-Dateien laden und validieren
- Audio in Segmente aufteilen
- FFT berechnen
- Grundfrequenz erkennen
- Obertonamplituden extrahieren

Keine CSV-Verarbeitung, keine Labels und kein Modelltraining.
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile


# ============================================================
# CONFIGURATION
# ============================================================

class ProcessingConfig:
    """Zentrale Parameter der Audioverarbeitung."""

    SAMPLE_RATE = 44100
    CHANNELS = 1
    RECORDING_DURATION = 1.0

    N_SEGMENTS = 9

    FFT_SIZE = 16384
    WINDOW = "hann"

    MIN_F0 = 70.0
    MAX_F0 = 1500.0

    N_HARMONICS = 10

    # Untere Grenze für die Spektralamplitude
    EPSILON = 1e-12


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(filepath):
    """
    Lädt eine WAV-Datei und konvertiert sie in Float32.

    Erwartet:
    - 44100 Hz
    - Mono
    - 16-bit PCM
    - 1 Sekunde

    Returns:
        audio_data: numpy array mit Werten zwischen -1 und 1
        sample_rate: Sampling Rate
    """

    sample_rate, audio_data = wavfile.read(filepath)

    if sample_rate != ProcessingConfig.SAMPLE_RATE:
        raise ValueError(
            f"Falsche Sampling Rate: {sample_rate} Hz"
        )

    if audio_data.ndim != 1:
        raise ValueError("Audiodatei muss Mono sein.")

    if audio_data.dtype != np.int16:
        raise ValueError(
            f"Erwartet wird 16-bit PCM, erhalten: {audio_data.dtype}"
        )

    expected_samples = int(
        ProcessingConfig.SAMPLE_RATE
        * ProcessingConfig.RECORDING_DURATION
    )

    if len(audio_data) != expected_samples:
        raise ValueError(
            f"Falsche Aufnahmelänge: {len(audio_data)} Samples. "
            f"Erwartet: {expected_samples}."
        )

    # Int16 -> Float32
    audio_data = audio_data.astype(np.float32) / 32768.0

    return audio_data, sample_rate


# ============================================================
# AUDIO VALIDATION
# ============================================================

def validate_audio(audio_data, sample_rate):
    """
    Validiert Audiodaten unabhängig von ihrer Quelle.

    Kann sowohl für geladene WAV-Dateien als auch
    für Audiodaten aus einer Live-Aufnahme verwendet werden.
    """

    if sample_rate != ProcessingConfig.SAMPLE_RATE:
        raise ValueError("Sampling Rate muss 44100 Hz betragen.")

    audio_data = np.asarray(audio_data, dtype=np.float32)

    if audio_data.ndim != 1:
        raise ValueError("Audiodaten müssen Mono sein.")

    if len(audio_data) == 0:
        raise ValueError("Audiodaten sind leer.")

    if not np.all(np.isfinite(audio_data)):
        raise ValueError("Audiodaten enthalten ungültige Werte.")

    return audio_data


# ============================================================
# SEGMENTATION
# ============================================================

def split_audio(audio_data, n_segments=None):
    """
    Teilt eine Aufnahme in gleich grosse Segmente.

    Standard:
        1 Sekunde -> 9 Segmente
        44100 Samples -> 9 x 4900 Samples

    Returns:
        Liste mit neun numpy arrays.
    """

    if n_segments is None:
        n_segments = ProcessingConfig.N_SEGMENTS

    if n_segments < 1 or len(audio_data) < n_segments:
        raise ValueError("Ungültige Anzahl an Segmenten.")

    segments = np.array_split(audio_data, n_segments)

    return segments


# ============================================================
# FUNDAMENTAL FREQUENCY DETECTION
# ============================================================

def estimate_fundamental(audio_data, sample_rate):
    """
    Schätzt die Grundfrequenz mithilfe der Autokorrelation.

    Die Autokorrelation sucht nach der Periodizität
    des Signals.

    Returns:
        fundamental_frequency in Hz
    """

    signal = np.asarray(audio_data, dtype=np.float64)

    # Mittelwert entfernen
    signal = signal - np.mean(signal)

    # Fenster anwenden
    signal *= np.hanning(len(signal))

    if np.max(np.abs(signal)) < ProcessingConfig.EPSILON:
        raise ValueError("Segment enthält kein ausreichendes Signal.")

    # Autokorrelation effizient über FFT
    fft_size = 1 << (2 * len(signal) - 1).bit_length()

    spectrum = np.fft.rfft(signal, n=fft_size)

    autocorrelation = np.fft.irfft(
        spectrum * np.conjugate(spectrum),
        n=fft_size
    )[:len(signal)]

    if autocorrelation[0] <= ProcessingConfig.EPSILON:
        raise ValueError("Grundfrequenz konnte nicht bestimmt werden.")

    autocorrelation /= autocorrelation[0]

    # Zulässiger Frequenzbereich
    min_lag = max(
        1,
        int(sample_rate / ProcessingConfig.MAX_F0)
    )

    max_lag = min(
        len(signal) - 2,
        int(sample_rate / ProcessingConfig.MIN_F0)
    )

    if min_lag >= max_lag:
        raise ValueError("Segment ist für die F0-Erkennung zu kurz.")

    # Beste Periodendauer suchen
    search = autocorrelation[min_lag:max_lag + 1]

    peak_index = np.argmax(search)
    lag = min_lag + peak_index

    # Parabolische Interpolation zur Verbesserung
    # der Frequenzschätzung
    if 1 <= lag < len(autocorrelation) - 1:

        left = autocorrelation[lag - 1]
        center = autocorrelation[lag]
        right = autocorrelation[lag + 1]

        denominator = left - 2 * center + right

        if abs(denominator) > ProcessingConfig.EPSILON:

            correction = 0.5 * (left - right) / denominator
            lag = lag + correction

    return sample_rate / lag


# ============================================================
# FFT / SPECTRUM
# ============================================================

def calculate_spectrum(audio_data, sample_rate):
    """
    Berechnet das einseitige Amplitudenspektrum.

    Verwendet:
    - Hann-Fenster
    - Zero Padding
    - Real FFT

    Returns:
        frequencies: Frequenzachse in Hz
        amplitudes: Amplitudenspektrum
    """

    signal = np.asarray(audio_data, dtype=np.float64)

    window = np.hanning(len(signal))

    windowed_signal = signal * window

    fft_size = max(
        ProcessingConfig.FFT_SIZE,
        1 << (len(signal) - 1).bit_length()
    )

    fft_result = np.fft.rfft(
        windowed_signal,
        n=fft_size
    )

    # Amplitudenspektrum korrigiert für Fensterverstärkung
    amplitudes = (
        2.0 * np.abs(fft_result) / np.sum(window)
    )

    frequencies = np.fft.rfftfreq(
        fft_size,
        d=1.0 / sample_rate
    )

    return frequencies, amplitudes


# ============================================================
# HARMONIC EXTRACTION
# ============================================================

def get_amplitude_at_frequency(
    frequencies,
    amplitudes,
    target_frequency
):
    """
    Ermittelt die stärkste Amplitude in der Umgebung
    einer bestimmten Frequenz.

    Dadurch werden kleine Abweichungen zwischen
    FFT-Bin und tatsächlicher Frequenz berücksichtigt.
    """

    frequency_resolution = frequencies[1] - frequencies[0]

    tolerance = 2 * frequency_resolution

    lower = target_frequency - tolerance
    upper = target_frequency + tolerance

    indices = np.where(
        (frequencies >= lower) &
        (frequencies <= upper)
    )[0]

    if len(indices) == 0:
        return 0.0

    return float(np.max(amplitudes[indices]))


def extract_harmonics(
    frequencies,
    amplitudes,
    fundamental_frequency
):
    """
    Extrahiert die ersten zehn Harmonischen.

    Die Amplituden werden relativ zur Grundschwingung
    in dB angegeben.

    Returns:
        Dictionary:
            harmonic_1_db
            harmonic_2_db
            ...
            harmonic_10_db
    """

    fundamental_amplitude = get_amplitude_at_frequency(
        frequencies,
        amplitudes,
        fundamental_frequency
    )

    if fundamental_amplitude <= ProcessingConfig.EPSILON:
        raise ValueError("Grundschwingung nicht gefunden.")

    features = {}

    for harmonic in range(
        1,
        ProcessingConfig.N_HARMONICS + 1
    ):

        target_frequency = (
            harmonic * fundamental_frequency
        )

        if target_frequency >= frequencies[-1]:
            amplitude = 0.0

        else:
            amplitude = get_amplitude_at_frequency(
                frequencies,
                amplitudes,
                target_frequency
            )

        # Verhältnis zur Grundschwingung
        relative_amplitude = (
            amplitude / fundamental_amplitude
        )

        # Umrechnung in dB
        harmonic_db = 20 * np.log10(
            max(
                relative_amplitude,
                ProcessingConfig.EPSILON
            )
        )

        features[f"harmonic_{harmonic}_db"] = float(
            harmonic_db
        )

    return features


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(audio_data, sample_rate):
    """
    Verarbeitet EIN einzelnes Audiosegment.

    Diese Funktion ist die zentrale Schnittstelle
    für Dataset und spätere Live-Klassifikation.

    Input:
        audio_data: numpy array
        sample_rate: 44100 Hz

    Output:
        Dictionary mit Frequenz- und Obertonmerkmalen.
    """

    audio_data = validate_audio(
        audio_data,
        sample_rate
    )

    # RMS vor der Spektralnormalisierung
    rms = float(
        np.sqrt(np.mean(audio_data ** 2))
    )

    # Grundfrequenz bestimmen
    fundamental_frequency = estimate_fundamental(
        audio_data,
        sample_rate
    )

    # FFT berechnen
    frequencies, amplitudes = calculate_spectrum(
        audio_data,
        sample_rate
    )

    # Harmonische extrahieren
    harmonic_features = extract_harmonics(
        frequencies,
        amplitudes,
        fundamental_frequency
    )

    features = {
        "fundamental_hz": float(fundamental_frequency),
        "rms": rms,
    }

    features.update(harmonic_features)

    return features


# ============================================================
# COMPLETE RECORDING PROCESSING
# ============================================================

def process_recording(
    audio_data,
    sample_rate,
    recording_id=None
):
    """
    Verarbeitet eine vollständige Aufnahme.

    1. Validierung
    2. Segmentierung in neun Teile
    3. Feature Extraction für jedes Segment

    Returns:
        Liste mit neun Dictionaries.

    Labels und CSV-Speicherung übernimmt create_dataset.py.
    """

    audio_data = validate_audio(
        audio_data,
        sample_rate
    )

    segments = split_audio(audio_data)

    results = []

    for index, segment in enumerate(segments, start=1):

        features = extract_features(
            segment,
            sample_rate
        )

        result = {
            "recording_id": recording_id,
            "segment": index,
        }

        result.update(features)

        results.append(result)

    return results


# ============================================================
# FILE PROCESSING CONVENIENCE FUNCTION
# ============================================================

def process_wav_file(filepath, recording_id=None):
    """
    Lädt und verarbeitet eine vollständige WAV-Datei.

    Praktische Schnittstelle für create_dataset.py.
    """

    audio_data, sample_rate = load_audio(filepath)

    return process_recording(
        audio_data,
        sample_rate,
        recording_id
    )

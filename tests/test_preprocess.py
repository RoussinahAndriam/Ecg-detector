import numpy as np
import pytest
import sys
sys.path.append('src')

try:
    from preprocess import bandpass_filter, normalize, extract_beats
    PREPROCESS_AVAILABLE = True
except ImportError:
    PREPROCESS_AVAILABLE = False


@pytest.mark.skipif(not PREPROCESS_AVAILABLE, reason="preprocess.py absent")
def test_bandpass_filter_preserves_length():
    """Le filtre doit préserver la longueur du signal."""
    signal = np.random.randn(1000)
    filtered = bandpass_filter(signal)
    assert len(filtered) == len(signal)


@pytest.mark.skipif(not PREPROCESS_AVAILABLE, reason="preprocess.py absent")
def test_normalize_mean_zero():
    """Après normalisation, la moyenne doit être ~0."""
    signal = np.array([1, 2, 3, 4, 5])
    normalized = normalize(signal)
    assert abs(np.mean(normalized)) < 1e-6


@pytest.mark.skipif(not PREPROCESS_AVAILABLE, reason="preprocess.py absent")
def test_normalize_std_one():
    """Après normalisation, l'écart-type doit être ~1."""
    signal = np.array([1, 2, 3, 4, 5])
    normalized = normalize(signal)
    assert abs(np.std(normalized) - 1.0) < 1e-6


@pytest.mark.skipif(not PREPROCESS_AVAILABLE, reason="preprocess.py absent")
def test_extract_beats_shape():
    """L'extraction doit renvoyer la bonne forme."""
    signal = np.random.randn(1000)
    peaks = np.array([200, 400, 600])
    beats = extract_beats(signal, peaks, window=100)
    assert beats.shape == (3, 200)


@pytest.mark.skipif(not PREPROCESS_AVAILABLE, reason="preprocess.py absent")
def test_extract_beats_empty():
    """Si aucun pic, l'extraction doit renvoyer un tableau vide."""
    signal = np.random.randn(1000)
    peaks = np.array([]).astype(int)
    beats = extract_beats(signal, peaks, window=100)
    assert len(beats) == 0

def synthetic_ecg(fs, seconds=10, bpm=60):
    """Pics R étroits suivis d'ondes T larges."""
    t = np.arange(int(seconds * fs)) / fs
    beats = np.arange(0.5, seconds, 60 / bpm)
    r = sum(np.exp(-((t - b) / 0.012) ** 2) for b in beats)
    return r + sum(0.35 * np.exp(-((t - b - 0.3) / 0.05) ** 2) for b in beats)


@pytest.mark.parametrize("fs", [100, 250, 360, 500])
def test_heart_rate_independent_of_sampling_rate(fs):
    """Les ondes T ne sont pas comptées, quelle que soit la fréquence."""
    from preprocess import prepare_beats, mean_heart_rate
    _, features, peaks, kept = prepare_beats(synthetic_ecg(fs), fs=fs)
    assert len(peaks) == 10
    assert len(features) == len(kept)
    assert abs(mean_heart_rate(peaks) - 60) < 1


def test_labels_follow_annotation_position():
    """L'étiquette vient de l'annotation la plus proche, pas de son rang."""
    from train import label_beats
    samples = [10, 200, 500, 800]
    symbols = ["+", "N", "V", "A"]
    assert label_beats([205, 350, 498, 803], samples, symbols).tolist() == [0, -1, 1, 2]

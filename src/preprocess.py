import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks

FS = 360  # fréquence de la base MIT-BIH, sur laquelle le modèle est entraîné

def load_ecg_record(record_path, channel=0):
    """Charge un enregistrement ECG MIT-BIH."""
    record = wfdb.rdrecord(record_path)
    signal = record.p_signal[:, channel]
    annotation = wfdb.rdann(record_path, 'atr')
    return signal, annotation.sample, annotation.symbol

def bandpass_filter(signal, lowcut=0.5, highcut=45.0, fs=360, order=4):
    """Filtre passe-bande pour éliminer bruit et dérive baseline."""
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return filtfilt(b, a, signal)

def normalize(signal):
    """Normalisation z-score."""
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

def detect_r_peaks(signal, fs=FS):
    """
    Détecte les pics R (principe de Pan-Tompkins).
    L'énergie dans la bande 5-20 Hz fait ressortir les complexes QRS ;
    le seuil est local (fenêtre de ±5 s) pour écarter les ondes T.
    """
    qrs = bandpass_filter(signal, 5, 20, fs, order=2)
    width = max(1, int(0.12 * fs))
    energy = np.convolve(qrs ** 2, np.ones(width) / width, "same")
    candidates, _ = find_peaks(energy, distance=max(1, int(0.25 * fs)))
    if len(candidates) == 0:
        return candidates

    heights = energy[candidates]
    radius = int(0.08 * fs)
    peaks = []
    for c, height in zip(candidates, heights):
        near = heights[np.abs(candidates - c) <= 5 * fs]
        level = np.median(near[near >= 0.3 * np.percentile(near, 90)])
        if height >= 0.2 * level:
            start = max(0, c - radius)
            peaks.append(start + int(np.argmax(np.abs(qrs[start:c + radius + 1]))))
    return np.unique(peaks)

def extract_beats(signal, r_peaks, window=180):
    """Extrait une fenêtre autour de chaque pic R."""
    beats = []
    for r in r_peaks:
        if r - window < 0 or r + window > len(signal):
            continue
        beats.append(signal[r-window:r+window])
    return np.array(beats)

def rr_features(r_peaks, fs=FS):
    """
    Rythme autour de chaque pic : intervalles RR précédent et suivant,
    relatifs à la médiane du signal puis à la médiane locale (±5 battements).
    """
    if len(r_peaks) < 2:
        return np.ones((len(r_peaks), 4))
    rr = np.diff(r_peaks) / fs
    median = np.median(rr)
    around = np.column_stack([np.r_[median, rr], np.r_[rr, median]]) / median
    local = np.array([
        np.median(around[max(0, i - 5):i + 6, 0]) for i in range(len(around))
    ])
    return np.column_stack([around, around / local[:, None]])


def prepare_beats(raw_signal, fs=FS, window=180):
    """
    Traitement commun à l'entraînement, à l'API et au monitoring.
    Renvoie (battements, entrées du modèle, pics R, pic R de chaque battement).
    Les positions sont exprimées à 360 Hz, fréquence d'entraînement du modèle.
    """
    signal = np.asarray(raw_signal, dtype=float)
    if fs != FS:
        n = int(round(len(signal) * FS / fs))
        signal = np.interp(np.arange(n) / FS, np.arange(len(signal)) / fs, signal)

    signal = normalize(bandpass_filter(signal))
    r_peaks = detect_r_peaks(signal)
    beats = extract_beats(signal, r_peaks, window)
    if len(beats) == 0:
        return beats, np.empty((0, 0)), r_peaks, np.array([], dtype=int)

    kept = (r_peaks - window >= 0) & (r_peaks + window <= len(signal))
    features = np.hstack([beats[:, ::6], rr_features(r_peaks)[kept]])
    return beats, features, r_peaks, r_peaks[kept]


def mean_heart_rate(r_peaks, fs=FS):
    """Rythme cardiaque moyen (BPM), ou None s'il y a moins de deux pics."""
    if len(r_peaks) < 2:
        return None
    return float(60.0 / (np.mean(np.diff(r_peaks)) / fs))


if __name__ == "__main__":
    # Test rapide sur un enregistrement
    print("🔬 Test du pipeline de prétraitement...")
    signal, _, _ = load_ecg_record("data/mitbih/100")
    beats, features, peaks, _ = prepare_beats(signal)
    print(f"✅ Nombre de battements extraits : {len(beats)}")
    print(f"✅ Forme d'un battement : {beats[0].shape}")
    print(f"✅ Nombre de pics R : {len(peaks)}")

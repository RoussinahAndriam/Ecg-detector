"""
Module de calcul du rythme cardiaque à partir d'un signal ECG.
Gère les signaux courts via notre propre détecteur si NeuroKit2 échoue.
"""
import numpy as np
import neurokit2 as nk

from preprocess import detect_r_peaks


def calculate_heart_rate(signal: np.ndarray, fs: int = 360) -> dict:
    """Calcule le rythme cardiaque depuis un signal ECG."""
    signal = np.nan_to_num(signal, nan=0.0)

    # Garde-fou : signal trop petit
    if len(signal) < fs * 0.5:
        return {
            "error": f"Signal trop court ({len(signal)} échantillons, min {int(fs*0.5)})",
            "num_beats_detected": 0,
        }

    r_peaks = None
    method = "neurokit2"

    # Tentative NeuroKit2
    try:
        signals, info = nk.ecg_process(signal, sampling_rate=fs)
        r_peaks = info["ECG_R_Peaks"]
        if len(r_peaks) < 2:
            raise ValueError("Pas assez de pics détectés par NeuroKit2")
    except Exception:
        # Repli sur notre détecteur
        method = "fallback"
        try:
            r_peaks = detect_r_peaks(signal, fs)
        except Exception as e:
            return {"error": f"Détection impossible : {str(e)}"}

    if r_peaks is None or len(r_peaks) < 2:
        return {
            "error": "Pas assez de battements détectés",
            "num_beats_detected": int(len(r_peaks)) if r_peaks is not None else 0,
        }

    # Calculs
    rr_intervals = np.diff(r_peaks) / fs
    mean_rr = np.mean(rr_intervals)
    heart_rate_bpm = 60.0 / mean_rr if mean_rr > 0 else 0.0
    sdnn = np.std(rr_intervals) * 1000.0

    if heart_rate_bpm < 60:
        rhythm = "Bradycardie (lent)"
    elif heart_rate_bpm > 100:
        rhythm = "Tachycardie (rapide)"
    else:
        rhythm = "Normal"

    return {
        "heart_rate_bpm": round(float(heart_rate_bpm), 1),
        "rhythm": rhythm,
        "num_beats_detected": int(len(r_peaks)),
        "mean_rr_seconds": round(float(mean_rr), 3),
        "rr_variability_ms": round(float(sdnn), 1),
        "irregular": bool(sdnn > 150),
        "method": method,
    }
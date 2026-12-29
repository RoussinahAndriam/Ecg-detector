import os
import sys
import wfdb
import numpy as np
import pandas as pd

sys.path.append("src")
from preprocess import bandpass_filter, normalize, detect_r_peaks, extract_beats

RECORDS = ["100", "101", "103", "105", "106"]
OUT = "reports/reference_features.csv"


def extract_features_per_beat(record_name):
    record = wfdb.rdrecord(f"data/mitbih/{record_name}")
    sig = record.p_signal[:, 0]
    fs = record.fs

    filtered = bandpass_filter(sig, fs=fs)
    filtered = normalize(filtered)
    peaks = detect_r_peaks(filtered, fs=fs)
    beats = extract_beats(filtered, peaks)

    heart_rate = (len(peaks) / (len(sig) / fs)) * 60 if len(sig) > 0 else 75

    rows = []
    for i, beat in enumerate(beats):
        rows.append({
            "record": record_name,
            "beat_idx": i,
            "mean": float(np.mean(beat)),
            "std": float(np.std(beat)),
            "min": float(np.min(beat)),
            "max": float(np.max(beat)),
            "r_peaks_count": int(len(peaks)),
            "heart_rate": float(heart_rate),
        })
    return rows


if __name__ == "__main__":
    all_rows = []
    for r in RECORDS:
        print(f"Extraction {r}...")
        all_rows.extend(extract_features_per_beat(r))

    df = pd.DataFrame(all_rows)
    os.makedirs("reports", exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Référence sauvegardée : {OUT} ({len(df)} battements)")
    print(df.describe())
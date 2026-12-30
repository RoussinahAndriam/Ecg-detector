import os
import sys
import wfdb
import numpy as np
import pandas as pd

sys.path.append("src")
from preprocess import prepare_beats, mean_heart_rate
from train import TRAIN_RECORDS

OUT = "reports/reference_features.csv"
SEGMENT_SECONDS = 10


def extract_features_per_beat(record_name):
    """
    Une ligne par battement, comme dans les logs de l'API. L'enregistrement est
    découpé en extraits de 10 s (un par minute) pour ressembler à une requête réelle.
    """
    record = wfdb.rdrecord(f"data/mitbih/{record_name}")
    sig, fs = record.p_signal[:, 0], record.fs

    rows = []
    for start in range(0, len(sig) - SEGMENT_SECONDS * fs + 1, 60 * fs):
        beats, _, peaks, _ = prepare_beats(sig[start:start + SEGMENT_SECONDS * fs], fs=fs)
        heart_rate = mean_heart_rate(peaks)
        if heart_rate is None:
            continue
        for beat in beats:
            rows.append({
                "record": record_name,
                "mean": float(np.mean(beat)),
                "std": float(np.std(beat)),
                "min": float(np.min(beat)),
                "max": float(np.max(beat)),
                "r_peaks_count": len(beats),
                "heart_rate": heart_rate,
            })
    return rows


if __name__ == "__main__":
    all_rows = []
    for r in TRAIN_RECORDS:
        print(f"Extraction {r}...")
        all_rows.extend(extract_features_per_beat(r))

    df = pd.DataFrame(all_rows)
    os.makedirs("reports", exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Référence sauvegardée : {OUT} ({len(df)} battements)")
    print(df.describe())
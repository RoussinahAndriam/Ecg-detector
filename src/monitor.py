import os
import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

REFERENCE_CSV = "reports/reference_features.csv"
CURRENT_CSV = "logs/predictions.csv"
OUTPUT_HTML = "reports/drift_report.html"
OUTPUT_NO_DRIFT = "reports/drift_no_change.html"

FEATURES = ["mean", "std", "min", "max", "r_peaks_count", "heart_rate"]


def build_current_data(n=200, drift=False, seed=7):
    """
    Données de production.
    - Si drift=False et que logs/predictions.csv existe avec assez de lignes,
      on utilise les vraies prédictions loguées par l'API.
    - Sinon, on génère un lot simulé (réaliste, avec ou sans dérive).
    """
    if not drift and os.path.exists(CURRENT_CSV):
        df = pd.read_csv(CURRENT_CSV)
        if set(FEATURES).issubset(df.columns) and len(df) >= 20:
            return df[FEATURES].copy()

    rng = np.random.default_rng(seed)

    if drift:
        # Dérive simulée : patients plus âgés, signaux plus bruités
        return pd.DataFrame({
            "mean": rng.normal(0.4, 1.4, n),
            "std": rng.normal(1.5, 0.4, n),
            "min": rng.normal(-2.5, 0.5, n),
            "max": rng.normal(2.5, 0.5, n),
            "r_peaks_count": rng.integers(50, 75, n),
            "heart_rate": rng.normal(60, 10, n),
        })

    # Pas de dérive
    return pd.DataFrame({
        "mean": rng.normal(0, 1, n),
        "std": rng.normal(1, 0.2, n),
        "min": rng.normal(-2, 0.3, n),
        "max": rng.normal(2, 0.3, n),
        "r_peaks_count": rng.integers(70, 90, n),
        "heart_rate": rng.normal(75, 5, n),
    })


def run_drift(reference_df, current_df, out_html, label):
    print(f"\n=== {label} ===")
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=current_df)
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    report.save_html(out_html)

    result = report.as_dict()
    drift = result["metrics"][0]["result"]["dataset_drift"]
    share = result["metrics"][0]["result"]["drift_share"]
    print(f"Dataset Drift : {drift} — share: {share * 100:.1f}%")
    return drift


def main():
    if not os.path.exists(REFERENCE_CSV):
        raise FileNotFoundError(
            "Lance d'abord `python src/build_reference_features.py` "
            "pour générer la référence réelle."
        )

    reference = pd.read_csv(REFERENCE_CSV)[FEATURES]
    print(f"Référence : {len(reference)} enregistrements MIT-BIH")

    # Scénario 1 : production normale
    current_normal = build_current_data(drift=False)
    run_drift(reference, current_normal, OUTPUT_NO_DRIFT, "Production normale")

    # Scénario 2 : production avec dérive
    current_drift = build_current_data(drift=True)
    run_drift(reference, current_drift, OUTPUT_HTML, "Production avec dérive")


if __name__ == "__main__":
    main()
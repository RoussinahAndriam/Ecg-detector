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


def build_current_data(reference, n=200, drift=False, seed=7):
    """
    Données de production.
    - Si drift=False et que logs/predictions.csv existe avec assez de lignes,
      on utilise les vraies prédictions loguées par l'API.
    - Sinon, on simule un lot tiré de la référence, avec ou sans dérive.
    """
    if not drift and os.path.exists(CURRENT_CSV):
        df = pd.read_csv(CURRENT_CSV)
        if set(FEATURES).issubset(df.columns) and len(df) >= 20:
            print(f"Données courantes : {len(df)} battements logués par l'API")
            return df[FEATURES].copy()

    current = reference.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    print(f"Données courantes : {n} battements simulés")
    if drift:
        # Dérive simulée : signaux plus bruités, rythme plus lent
        rng = np.random.default_rng(seed)
        current["mean"] += rng.normal(0.4, 0.3, n)
        current["std"] *= rng.normal(1.5, 0.2, n)
        current["min"] -= rng.normal(1.5, 0.5, n)
        current["heart_rate"] *= rng.normal(0.7, 0.05, n)
    return current


def run_drift(reference_df, current_df, out_html, label):
    print(f"\n=== {label} ===")
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=current_df)
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    report.save_html(out_html)

    result = report.as_dict()
    drift = result["metrics"][0]["result"]["dataset_drift"]
    share = result["metrics"][0]["result"]["share_of_drifted_columns"]
    print(f"Dataset Drift : {drift} — colonnes en dérive : {share * 100:.1f}%")
    return drift


def main():
    if not os.path.exists(REFERENCE_CSV):
        raise FileNotFoundError(
            "Lance d'abord `python src/build_reference_features.py` "
            "pour générer la référence réelle."
        )

    reference = pd.read_csv(REFERENCE_CSV)[FEATURES]
    print(f"Référence : {len(reference)} battements MIT-BIH")

    # Scénario 1 : production normale
    current_normal = build_current_data(reference, drift=False)
    run_drift(reference, current_normal, OUTPUT_NO_DRIFT, "Production normale")

    # Scénario 2 : production avec dérive
    current_drift = build_current_data(reference, drift=True)
    run_drift(reference, current_drift, OUTPUT_HTML, "Production avec dérive")


if __name__ == "__main__":
    main()

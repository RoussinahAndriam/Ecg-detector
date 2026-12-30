import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import os
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, recall_score

sys.path.append('src')
from preprocess import load_ecg_record, prepare_beats

# Les battements de fusion (F) sont écartés : ni atriaux, ni ventriculaires purs.
LABEL_MAP = {'N': 0, 'L': 0, 'R': 0, 'V': 1, 'A': 2}
CLASS_NAMES = ["Normal", "Ventricular", "Atrial"]
BEAT_SYMBOLS = list("NLRBAaJSVrFejnE/fQ?")

# Séparation usuelle de MIT-BIH par patient : aucun patient de test n'est vu
# à l'entraînement. Les enregistrements avec pacemaker sont exclus.
TRAIN_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]
TEST_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]


def label_beats(peaks, samples, symbols, tolerance=54):
    """
    Associe chaque pic à l'annotation de battement la plus proche
    (à moins de 150 ms). Renvoie -1 si aucune ne correspond.
    """
    is_beat = np.isin(symbols, BEAT_SYMBOLS)
    samples, symbols = np.asarray(samples)[is_beat], np.asarray(symbols)[is_beat]
    labels = []
    for peak in peaks:
        i = np.searchsorted(samples, peak)
        near = [k for k in (i - 1, i) if 0 <= k < len(samples)]
        best = min(near, key=lambda k: abs(samples[k] - peak), default=None)
        if best is None or abs(samples[best] - peak) > tolerance:
            labels.append(-1)
        else:
            labels.append(LABEL_MAP.get(symbols[best], -1))
    return np.array(labels, dtype=int)


def prepare_dataset(records):
    X, y = [], []
    for rec in records:
        print(f"  Traitement de {rec}...")
        signal, samples, symbols = load_ecg_record(f"data/mitbih/{rec}")
        _, features, _, peaks = prepare_beats(signal)
        labels = label_beats(peaks, samples, symbols)
        X.append(features[labels >= 0])
        y.append(labels[labels >= 0])
    return np.concatenate(X), np.concatenate(y)


if __name__ == "__main__":
    missing = [r for r in TRAIN_RECORDS + TEST_RECORDS
               if not all(os.path.exists(f"data/mitbih/{r}.{e}") for e in ("dat", "hea", "atr"))]
    if missing:
        sys.exit(f"Enregistrements manquants : {', '.join(missing)}\n"
                 "Lancez d'abord : python src/download_data.py")

    mlflow.set_experiment("ecg-arrhythmia-detection")

    X_train, y_train = prepare_dataset(TRAIN_RECORDS)
    X_test, y_test = prepare_dataset(TEST_RECORDS)
    print(f"\n  Entraînement : {X_train.shape}, classes {np.bincount(y_train)}")
    print(f"  Test : {X_test.shape}, classes {np.bincount(y_test)}")

    with mlflow.start_run():
        params = {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 5,
                  "class_weight": "balanced_subsample", "random_state": 42}
        mlflow.log_params(params)

        model = RandomForestClassifier(**params, n_jobs=4)
        model.fit(X_train, y_train)
        model.n_jobs = 1  # l'API ne prédit que quelques battements à la fois

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", acc)
        for name, recall in zip(CLASS_NAMES, recall_score(y_test, y_pred, average=None)):
            mlflow.log_metric(f"recall_{name}", recall)
        mlflow.sklearn.log_model(model, "model")

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/ecg_model.pkl", compress=3)

        print(f"  Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
        print("  Modèle sauvegardé dans models/ecg_model.pkl")

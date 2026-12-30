"""
API FastAPI pour la détection d'arythmies cardiaques.
"""
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
import csv
import os
from datetime import datetime

LOG_FILE = "logs/predictions.csv"


def log_prediction(signal, result):
    os.makedirs("logs", exist_ok=True)

    hr = result.get("heart_rate", 75)
    if isinstance(hr, dict):
        hr = hr.get("heart_rate_bpm", 75)

    row = {
        "timestamp": datetime.now().isoformat(),
        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "min": float(np.min(signal)),
        "max": float(np.max(signal)),
        "r_peaks_count": result.get("beats_analyzed", 0),
        "heart_rate": float(hr),
    }
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


import sys
sys.path.append('src')

from preprocess import FS, prepare_beats, mean_heart_rate
from image_processor import load_image, extract_signal
from heart_rate import calculate_heart_rate

app = FastAPI(
    title="ECG Arrhythmia Detector",
    description="Détection d'arythmies sur signal numérique OU image d'ECG",
    version="0.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    model = joblib.load("models/ecg_model.pkl")
    print("Modèle chargé avec succès")
except Exception as e:
    model = None
    print(f"Modèle non chargé : {e}")

CLASSES = {0: "Normal", 1: "Ventricular", 2: "Atrial"}


class ECGInput(BaseModel):
    signal: list[float]
    # Sous 100 Hz, la bande utile du filtre (45 Hz) n'est plus représentable
    fs: int = Field(default=FS, ge=100, le=10000)


def classify(features):
    """Classe majoritaire, part des battements concernés et détail par classe."""
    preds = model.predict(features)
    counts = np.bincount(preds, minlength=len(CLASSES))
    final = int(counts.argmax())
    return (
        CLASSES[final],
        float(counts[final] / len(preds)),
        {CLASSES[i]: int(n) for i, n in enumerate(counts)},
    )


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    try:
        with open("Interface.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return HTMLResponse("<h1>Interface.html introuvable</h1>", status_code=404)


@app.get("/status")
def status():
    return {"status": "OK", "message": "API is running"}


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict")
def predict(data: ECGInput):
    if model is None:
        return {"error": "Modèle non chargé."}

    raw_signal = np.array(data.signal, dtype=np.float64)
    if len(raw_signal) < data.fs:
        return {"error": "Signal trop court (1 seconde minimum)"}
    if not np.all(np.isfinite(raw_signal)):
        raise HTTPException(status_code=422, detail="Le signal contient des valeurs non finies")

    beats, features, r_peaks, _ = prepare_beats(raw_signal, fs=data.fs)
    if len(beats) == 0:
        return {"error": "Aucun battement détecté"}

    diagnosis, confidence, by_class = classify(features)
    hr = mean_heart_rate(r_peaks)
    if hr is None:  # un seul pic : estimation sur la durée du signal
        hr = 60.0 * len(r_peaks) / (len(raw_signal) / data.fs)

    result = {
        "diagnosis": diagnosis,
        "confidence": confidence,
        "beats_analyzed": len(beats),
        "beats_by_class": by_class,
        "heart_rate": float(hr),
    }

    for beat in beats:
        log_prediction(beat, {
            "beats_analyzed": len(beats),
            "heart_rate": float(hr),
        })

    return result


@app.post("/predict/image")
async def predict_from_image(
    file: UploadFile = File(...),
    duration_seconds: float = Form(..., ge=2, le=120, description="Durée couverte par le tracé"),
):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Format accepté : JPEG, PNG")

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Fichier vide")

    try:
        image = load_image(contents)
        signal = extract_signal(image, duration_seconds, fs=FS)
        heart_info = calculate_heart_rate(signal, fs=FS)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    diagnosis = None
    beats = None

    if model is not None:
        try:
            beats, features, _, _ = prepare_beats(signal)
            if len(beats) > 0:
                label, confidence, by_class = classify(features)
                diagnosis = {
                    "class": label,
                    "confidence": confidence,
                    "beats_analyzed": len(beats),
                    "beats_by_class": by_class,
                }
        except Exception as e:
            diagnosis = {"error": str(e)}

    result = {
        "image_info": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "heart_rate": heart_info,
        "diagnosis": diagnosis,
    }

    try:
        if beats is not None and len(beats) > 0:
            hr = heart_info.get("heart_rate_bpm", 75)
            for beat in beats:
                log_prediction(beat, {
                    "beats_analyzed": len(beats),
                    "heart_rate": hr,
                })
        else:
            log_prediction(signal, {
                "beats_analyzed": 0,
                "heart_rate": heart_info,
            })
    except Exception:
        pass

    return result

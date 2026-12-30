import os
import subprocess
import sys

import streamlit as st
import requests
from PIL import Image
import wfdb
import numpy as np

st.set_page_config(page_title="ECG Arrhythmia Detector", page_icon="🫀", layout="wide")

st.title("🫀 ECG Arrhythmia Detector")
st.markdown(
    "Interface de prédiction et de monitoring pour la détection d'arythmies "
    "sur signaux ECG (MIT-BIH Arrhythmia Database)."
)

st.sidebar.header("⚙️ Configuration")
# api_url = st.sidebar.text_input("URL de l'API FastAPI", "http://127.0.0.1:8000")
api_url = st.sidebar.text_input(
    "URL de l'API FastAPI", os.environ.get("API_URL") or "http://127.0.0.1:8000"
).strip().rstrip("/")
# --- SECTION 1 : SIGNAL NUMÉRIQUE ---
st.header("1. Prédiction sur signal numérique")
st.write(
    "Envoie un extrait ECG réel (5 secondes, 1800 points) issu de la base MIT-BIH "
    "à l'endpoint `/predict`."
)

if st.button("Lancer la prédiction (extrait MIT-BIH)"):
    try:
        record = wfdb.rdrecord("data/mitbih/100")
        signal = record.p_signal[:1800, 0].tolist()
        payload = {"signal": signal, "fs": 360}

        with st.spinner("Appel de l'API..."):
            response = requests.post(f"{api_url}/predict", json=payload)

        if response.status_code == 200:
            result = response.json()
            if "error" in result:
                st.warning(f"⚠️ {result['error']}")
            else:
                st.success("✅ Prédiction réussie")
                col1, col2, col3 = st.columns(3)
                col1.metric("Diagnostic", result.get("diagnosis", "N/A"))
                col2.metric("Confiance", f"{result.get('confidence', 0)*100:.1f}%")
                col3.metric("Battements analysés", result.get("beats_analyzed", 0))
        else:
            st.error(f"❌ Erreur API (code {response.status_code})")
    except FileNotFoundError:
        st.error("Fichier data/mitbih/100 introuvable. Lancez `python src/download_data.py`.")
    except requests.exceptions.ConnectionError:
        st.error("❌ API injoignable. Lancez `uvicorn src.api:app --reload`.")

st.divider()

# --- SECTION 2 : IMAGE ECG ---
st.header("2. Prédiction sur image ECG")
st.write("Uploader une image d'ECG (JPG, PNG) pour analyse via `/predict/image`.")

uploaded_file = st.file_uploader("Choisissez une image d'ECG", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Image ECG", use_column_width=True)

    duration = st.number_input(
        "Durée couverte par le tracé (secondes)", min_value=2.0, max_value=120.0, value=None
    )

    if st.button("Analyser l'image", disabled=duration is None):
        try:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            with st.spinner("Analyse en cours..."):
                response = requests.post(
                    f"{api_url}/predict/image", files=files, data={"duration_seconds": duration}
                )

            if response.status_code == 200:
                result = response.json()
                st.success("✅ Image analysée")

                diag = result.get("diagnosis") or {}
                hr = result.get("heart_rate", {})

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Diagnostic", diag.get("class", "N/A"))
                col2.metric("Confiance", f"{diag.get('confidence', 0)*100:.1f}%")
                col3.metric("Battements", diag.get("beats_analyzed", 0))
                col4.metric("Rythme cardiaque (BPM)", hr.get("heart_rate_bpm", "N/A"))

                with st.expander("Détails JSON"):
                    st.json(result)
            else:
                st.error(f"❌ Erreur API (code {response.status_code}) : {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("❌ API injoignable.")

st.divider()

# --- SECTION 3 : MONITORING EVIDENTLY ---
st.header("3. Monitoring Evidently AI (Data Drift)")
st.write(
    "Compare la distribution des features de référence (données d'entraînement) "
    "avec celle des données de production simulées. Un dataset drift est signalé "
    "si plus de 50 % des colonnes dérivent."
)

col1, col2 = st.columns([1, 2])
with col1:
    if st.button("🔄 Générer les rapports de dérive"):
        with st.spinner("Analyse Evidently..."):
            run = subprocess.run(
                [sys.executable, "src/monitor.py"], capture_output=True, text=True
            )
        if run.returncode == 0:
            st.success("Rapports générés")
        else:
            st.error("❌ Échec de la génération")
            st.code(run.stderr[-1500:])

with col2:
    report_choice = st.selectbox(
        "Rapport à afficher",
        ["reports/drift_report.html", "reports/drift_no_change.html"]
    )

try:
    with open(report_choice, "r", encoding="utf-8") as f:
        html_content = f.read()
    st.components.v1.html(html_content, height=800, scrolling=True)
except FileNotFoundError:
    st.warning("Rapport introuvable. Cliquez sur « Générer les rapports de dérive ».")
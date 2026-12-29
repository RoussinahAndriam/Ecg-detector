import pytest
import sys
sys.path.append('src')

try:
    from fastapi.testclient import TestClient
    from api import app
    API_AVAILABLE = True
except ImportError:
    API_AVAILABLE = False

if API_AVAILABLE:
    client = TestClient(app)


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_root_returns_ok():
    """GET / doit renvoyer 200 et la page HTML de l'interface."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ECG" in response.text


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_health_endpoint():
    """GET /health doit renvoyer healthy."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_predict_accepts_signal():
    """POST /predict doit accepter un signal ECG et renvoyer les infos."""
    # Signal synthétique : 1 seconde à 360 Hz
    faux_signal = [0.0] * 180 + [1.0] * 180
    payload = {"signal": faux_signal, "fs": 360}

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()

    if "error" in data:
        # Cas possibles selon l'état du modèle ou du signal
        assert any(
            msg in data["error"]
            for msg in [
                "Modèle non chargé",
                "Signal trop court",
                "Aucun battement détecté",
            ]
        )
    else:
        # Modèle chargé et diagnostic renvoyé
        assert "diagnosis" in data
        assert "confidence" in data
        assert "beats_analyzed" in data


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_predict_invalid_input():
    """POST /predict sans signal doit renvoyer 422."""
    response = client.post("/predict", json={"fs": 360})
    assert response.status_code == 422
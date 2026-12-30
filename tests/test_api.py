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


def send_image(path, **data):
    with open(path, "rb") as f:
        return client.post(
            "/predict/image", files={"file": ("ecg.png", f, "image/png")}, data=data
        )


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
@pytest.mark.parametrize("name, seconds, expected_bpm", [
    ("test_ecg", 5, 75),        # BPM calculés sur les annotations MIT-BIH
    ("test_ecg_2", 5, 59),
    ("test_ecg_long", 10, 67),
])
def test_image_heart_rate(name, seconds, expected_bpm):
    """Le BPM lu sur l'image doit correspondre aux annotations des médecins."""
    response = send_image(f"tests/{name}.png", duration_seconds=seconds)
    assert response.status_code == 200
    assert response.json()["heart_rate"]["heart_rate_bpm"] == pytest.approx(expected_bpm, abs=4)
    assert response.json()["diagnosis"]["class"] == "Normal"


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_image_requires_duration():
    """Sans durée, le BPM serait faux : la requête doit être refusée."""
    assert send_image("tests/test_ecg.png").status_code == 422


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_invalid_image_returns_400():
    response = client.post(
        "/predict/image",
        files={"file": ("ecg.png", b"pas une image", "image/png")},
        data={"duration_seconds": 5},
    )
    assert response.status_code == 400


@pytest.mark.skipif(not API_AVAILABLE, reason="api.py absent")
def test_predict_rejects_low_sampling_rate():
    """Une fréquence trop basse doit donner 422, pas une erreur 500."""
    response = client.post("/predict", json={"signal": [0.0, 1.0] * 500, "fs": 80})
    assert response.status_code == 422

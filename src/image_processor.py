"""
Module d'extraction de signal ECG depuis une image.
Utilise OpenCV pour :
1. Charger l'image
2. Garder les pixels sombres (la grille claire disparaît)
3. Supprimer le cadre et isoler le tracé (le texte est écarté)
4. Convertir le tracé en signal, à l'échelle de temps réelle
"""
import cv2
import numpy as np


def load_image(image_bytes: bytes) -> np.ndarray:
    """Charge une image depuis des bytes (upload HTTP)."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Impossible de décoder l'image. Format invalide.")
    return image


def isolate_trace(image: np.ndarray) -> np.ndarray:
    """Renvoie un masque booléen ne contenant que le tracé ECG."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 128:
        gray = 255 - gray

    dark = (gray < 120).astype(np.uint8) * 255
    h, w = dark.shape

    # Le cadre du graphique : très longues lignes droites
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(2, w // 2)), np.uint8))
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(2, int(h * 0.6)), 1), np.uint8))
    dark = cv2.subtract(dark, cv2.add(horizontal, vertical))

    # Le tracé est l'élément connecté le plus large
    joined = cv2.dilate(dark, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    if count > 1:
        widest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_WIDTH]))
        if stats[widest, cv2.CC_STAT_WIDTH] >= 0.3 * w:
            return (labels == widest) & (dark > 0)
    raise ValueError("Tracé ECG introuvable dans l'image (tracé sombre et continu attendu).")


def extract_signal(image: np.ndarray, duration_seconds: float, fs: int = 360) -> np.ndarray:
    """
    Convertit le tracé en signal échantillonné à `fs`.
    `duration_seconds` est la durée couverte par le tracé : elle ne peut pas
    se déduire des pixels, et le BPM en dépend directement.
    """
    trace = isolate_trace(image)
    columns = np.where(trace.any(axis=0))[0]
    top = np.array([np.argmax(trace[:, x]) for x in columns])
    bottom = np.array([trace.shape[0] - 1 - np.argmax(trace[::-1, x]) for x in columns])

    # Dans une colonne montante, on garde le point le plus loin de la ligne de base
    baseline = np.median((top + bottom) / 2)
    y = np.where(baseline - top >= bottom - baseline, top, bottom)

    samples = int(round(duration_seconds * fs))
    positions = np.linspace(columns[0], columns[-1], samples)
    signal = -np.interp(positions, columns, y)
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

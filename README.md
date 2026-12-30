# 🫀 ECG Arrhythmia Detector

Projet de détection d'arythmies cardiaques avec pipeline MLOps complet.

> Projet pédagogique : les résultats ne constituent pas un avis médical.

## Lancer l'application

Python 3.10 ou 3.11, depuis la racine du projet :

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --reload
```

- Interface : http://localhost:8000
- Documentation de l'API : http://localhost:8000/docs

Pour analyser une image, indiquez la **durée couverte par le tracé** : le BPM en dépend.
Exemples : `tests/test_ecg.png` (5 s), `tests/test_ecg_2.png` (5 s), `tests/test_ecg_long.png` (10 s).
L'image doit contenir un seul tracé, sombre et continu, sur fond clair.

Avec Docker : `docker build -t ecg . && docker run -p 8000:8000 ecg`

## Tests

```bash
python -m pytest tests/ -v
```

## Réentraîner le modèle (facultatif)

Un modèle entraîné est fourni dans `models/`.

```bash
python src/download_data.py   # base MIT-BIH, dans data/mitbih/
python src/train.py           # remplace models/ecg_model.pkl
```

## Monitoring et dashboard (facultatif)

Nécessite les données MIT-BIH. L'API doit tourner dans un autre terminal.

```bash
python src/build_reference_features.py
python src/monitor.py
streamlit run src/dashboard.py
```

## Performances du modèle

Mesurées sur 22 patients absents de l'entraînement (48 726 battements) :

| Classe | Précision | Rappel |
|---|---|---|
| Normal | 96 % | 98 % |
| Ventriculaire | 95 % | 87 % |
| Atrial | 18 % | 10 % |

La classe **Atrial n'est pas fiable** : ces battements ressemblent beaucoup aux battements normaux.
Le diagnostic affiché est la classe majoritaire ; consultez aussi le détail par classe.

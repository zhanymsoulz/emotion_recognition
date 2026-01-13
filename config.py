# config.py
from pathlib import Path

RAVDESS_ROOT = Path(__file__).resolve().parent / "ravdess"  # you set this
USE_SPEECH_ONLY = True  # False = include songs too

# RAVDESS emotion code -> your label (drop everything not listed)
EMOTION_MAP_4 = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
}

CLASSES = ["neutral", "happy", "sad", "angry"]

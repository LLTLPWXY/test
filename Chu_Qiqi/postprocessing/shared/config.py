import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(_ROOT, "-BCCL-CSA-2026--main", "release_data")
TASK1_DIR = os.path.join(DATA_DIR, "task1")
TASK2_DIR = os.path.join(DATA_DIR, "task2")
TASK3_DIR = os.path.join(DATA_DIR, "task3")

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

EMOTION_KEYS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
SENTIMENT_LABELS = ["positive", "neutral", "negative"]

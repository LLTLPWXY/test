import os

API_KEY = "sk-5222acdb2a1f4628b14d8ad5ede5b8d7"
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-v4-pro"

TEMPERATURE = 0.1
MAX_TOKENS = 4096

FEWSHOT_N_PER_LABEL = 5

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "-BCCL-CSA-2026--main", "release_data")
PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

TASK1_DIR = os.path.join(DATA_DIR, "task1")
TASK2_DIR = os.path.join(DATA_DIR, "task2")
TASK3_DIR = os.path.join(DATA_DIR, "task3")

EMOTION_KEYS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
SENTIMENT_LABELS = ["positive", "neutral", "negative"]

MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

AGENT_MAX_ITERATIONS = 8
AGENT_RETURN_INTERMEDIATE_STEPS = False
AGENT_REFRESH_INTERVAL = 25

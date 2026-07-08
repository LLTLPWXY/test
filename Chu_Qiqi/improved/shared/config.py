import datetime
import os
import sys

def _resolve_caller_dir() -> str:
    if sys.argv and sys.argv[0]:
        resolved = os.path.abspath(sys.argv[0])
        if os.path.exists(resolved):
            return os.path.dirname(resolved)
    return os.path.dirname(os.path.abspath(__file__))

_CALLER_DIR = _resolve_caller_dir()

API_KEY = "sk-5222acdb2a1f4628b14d8ad5ede5b8d7"
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-v4-pro"

TEMPERATURE = 0.1
MAX_TOKENS = 4096

FEWSHOT_N_PER_LABEL = 5

DATA_DIR = os.path.join(_CALLER_DIR, "..", "..", "-BCCL-CSA-2026--main", "release_data")
PROMPT_DIR = os.path.join(_CALLER_DIR, "..", "shared", "prompts")

_RUNS_ROOT = os.path.join(_CALLER_DIR, "output", "runs")
_LATEST_LINK = os.path.join(_CALLER_DIR, "output", "latest")
_output_dir = None


def set_output_dir(path: str) -> None:
    global _output_dir
    _output_dir = path


def get_output_dir() -> str:
    if _output_dir:
        return _output_dir
    return os.path.join(_CALLER_DIR, "output")


def output_dir() -> str:
    return get_output_dir()


def make_run_dir(strategy: str, limit: int, prompt_set: str = "default") -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    limit_label = f"l{limit}" if limit > 0 else "lfull"
    run_name = f"{strategy}_{limit_label}_{timestamp}"
    run_dir = os.path.join(_RUNS_ROOT, run_name)
    os.makedirs(run_dir, exist_ok=True)

    if os.path.islink(_LATEST_LINK):
        os.unlink(_LATEST_LINK)
    elif os.path.exists(_LATEST_LINK):
        os.rmdir(_LATEST_LINK)
    os.symlink(run_dir, _LATEST_LINK)

    set_output_dir(run_dir)
    return run_dir


TASK1_DIR = os.path.join(DATA_DIR, "task1")
TASK2_DIR = os.path.join(DATA_DIR, "task2")
TASK3_DIR = os.path.join(DATA_DIR, "task3")

EMOTION_KEYS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
SENTIMENT_LABELS = ["positive", "neutral", "negative"]

MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

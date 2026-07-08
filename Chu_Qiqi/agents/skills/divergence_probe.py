import os

from langchain_core.language_models import BaseChatModel

from config import PROMPT_DIR
from . import get_state, invoke_with_retry


def _load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


_PROMPT = _load_prompt("divergence_probe.txt")


def divergence_probe_func(
    llm: BaseChatModel,
    zh_text: str,
    en_text: str,
    book_context: str,
    trigger_signals: str,
) -> str:
    prompt = _PROMPT.format(
        zh_text=zh_text,
        en_text=en_text,
        book_context=book_context,
        trigger_signals=trigger_signals,
    )
    result = invoke_with_retry(llm, prompt)
    st = get_state()
    st.probe = result
    return result

import os

from langchain_core.language_models import BaseChatModel

from config import PROMPT_DIR
from . import get_state, invoke_with_retry


def _load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


_PROMPT = _load_prompt("emotion_inference.txt")


def emotion_inference_func(
    llm: BaseChatModel,
    text: str,
    book_context: str,
    genre_prior_note: str,
    fewshot_text: str,
    comprehension_output: str = "",
    imagery_output: str = "",
    probe_output: str = "",
) -> str:
    if not comprehension_output:
        st = get_state()
        comprehension_output = st.comprehension
    if not imagery_output:
        st = get_state()
        imagery_output = st.imagery
    if not probe_output:
        st = get_state()
        probe_output = st.probe

    prompt = _PROMPT.format(
        text=text,
        book_context=book_context,
        genre_prior_note=genre_prior_note,
        fewshot_text=fewshot_text,
        comprehension_output=comprehension_output or "(尚未获取)",
        imagery_output=imagery_output or "(尚未获取)",
        probe_output=probe_output or "(未触发不一致探针)",
    )
    return invoke_with_retry(llm, prompt)

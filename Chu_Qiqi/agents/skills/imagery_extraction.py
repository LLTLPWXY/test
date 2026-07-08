import os

from langchain_core.language_models import BaseChatModel

from config import PROMPT_DIR
from . import get_state, invoke_with_retry


def _load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


_PROMPT = _load_prompt("imagery_extraction.txt")


def imagery_extraction_func(
    llm: BaseChatModel,
    text: str,
    book_context: str,
    common_imageries: str,
    genre_note: str,
    comprehension_output: str = "",
) -> str:
    if not comprehension_output:
        st = get_state()
        comprehension_output = st.comprehension

    prompt = _PROMPT.format(
        text=text,
        book_context=book_context,
        common_imageries=common_imageries,
        genre_note=genre_note,
        comprehension_output=comprehension_output or "(尚未获取古文理解结果)",
    )
    result = invoke_with_retry(llm, prompt)
    st = get_state()
    st.imagery = result
    return result

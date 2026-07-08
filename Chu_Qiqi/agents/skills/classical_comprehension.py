import os

from langchain_core.language_models import BaseChatModel

from config import PROMPT_DIR
from . import get_state, invoke_with_retry


def _load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


_PROMPT = _load_prompt("classical_comprehension.txt")


def classical_comprehension_func(
    llm: BaseChatModel,
    text: str,
    book_context: str,
    genre_note: str,
) -> str:
    prompt = _PROMPT.format(
        text=text,
        book_context=book_context,
        genre_note=genre_note,
    )
    result = invoke_with_retry(llm, prompt)
    st = get_state()
    st.comprehension = result
    return result

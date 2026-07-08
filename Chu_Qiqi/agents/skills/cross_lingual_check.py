import os

from langchain_core.language_models import BaseChatModel

from config import PROMPT_DIR
from . import get_state, invoke_with_retry


def _load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


_PROMPT = _load_prompt("cross_lingual_check.txt")


def cross_lingual_check_func(
    llm: BaseChatModel,
    zh_result: str,
    en_result: str,
    book_context: str,
) -> str:
    prompt = _PROMPT.format(
        zh_result=zh_result,
        en_result=en_result,
        book_context=book_context,
    )
    result = invoke_with_retry(llm, prompt)
    st = get_state()
    st.cross_check = result
    return result

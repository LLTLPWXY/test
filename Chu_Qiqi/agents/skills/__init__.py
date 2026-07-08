import time
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel

from config import MAX_RETRIES


@dataclass
class SkillState:
    comprehension: str = ""
    imagery: str = ""
    probe: str = ""
    cross_check: str = ""


_state = SkillState()


def reset_state():
    global _state
    _state = SkillState()


def get_state() -> SkillState:
    return _state


def invoke_with_retry(llm: BaseChatModel, prompt: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            response = llm.invoke(prompt)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** attempt
                import sys
                print(f"  [skill retry {attempt+1}/{MAX_RETRIES}] {e}, wait {wait}s",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
            else:
                raise

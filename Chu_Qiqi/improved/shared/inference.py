import json
import os
import time
from typing import Any

from openai import OpenAI

from config import API_KEY, BASE_URL, MAX_RETRIES, MAX_TOKENS, MODEL_NAME, REQUEST_TIMEOUT, TEMPERATURE


class InferenceEngine:
    def __init__(self, model: str = MODEL_NAME, api_key: str | None = None):
        key = api_key or API_KEY
        if not key:
            raise ValueError(
                "DEEPSEEK_API_KEY environment variable not set. "
                "Set it or pass api_key parameter."
            )
        self.client = OpenAI(api_key=key, base_url=BASE_URL)
        self.model = model

    def chat(self, messages: list[dict], temperature: float = TEMPERATURE,
             max_tokens: int = MAX_TOKENS) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=REQUEST_TIMEOUT,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    wait = 2 ** attempt
                    print(f"  [retry {attempt + 1}/{MAX_RETRIES}] {e}, waiting {wait}s")
                    time.sleep(wait)
                else:
                    raise e

    def infer_batch(self, prompts: list[str], system_prompt: str = "",
                    temperature: float = TEMPERATURE) -> list[str]:
        results = []
        total = len(prompts)
        for i, prompt in enumerate(prompts):
            messages: list[dict] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            try:
                resp = self.chat(messages, temperature=temperature)
                results.append(resp)
                if (i + 1) % 10 == 0 or i == total - 1:
                    print(f"  [{i + 1}/{total}] completed")
            except Exception as e:
                print(f"  [{i + 1}/{total}] FAILED: {e}")
                results.append("")
        return results

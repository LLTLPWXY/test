import json
import os
import time
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

from config import (
    API_KEY, BASE_URL, EMOTION_KEYS, MODEL_NAME,
    PROMPT_DIR, SENTIMENT_LABELS, TEMPERATURE,
)
from context.book_knowledge import BOOK_KNOWLEDGE, Genre
from context.genre_calibration import GENRE_PRIORS
from context.stratified_fewshot import format_fewshot_text, format_pair_fewshot_text
from context.divergence_heuristic import prefilter_pair

from skills import reset_state, get_state
from skills.classical_comprehension import classical_comprehension_func
from skills.imagery_extraction import imagery_extraction_func
from skills.emotion_inference import emotion_inference_func
from skills.cross_lingual_check import cross_lingual_check_func
from skills.divergence_probe import divergence_probe_func

from cost_tracker import CostReport, ToolCallRecord, CostTracker

_print = print
def print(*args, **kwargs):
    _print(*args, **kwargs, flush=True)


def _load_prompt(name: str) -> str:
    with open(os.path.join(PROMPT_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


ORCHESTRATOR_SYSTEM = _load_prompt("orchestrator_system.txt")


DEFAULT_SYSTEM_PROMPT_EN = (
    "You are a sentiment analysis expert specialized in classical Chinese literature in English translation.\n"
    "Follow these steps:\n"
    "1. imagery_extraction — Extract imagery elements and map to emotional connotations\n"
    "2. emotion_inference — Produce final sentiment+emotion prediction\n\n"
    "Principle:\n"
    "- Imagery carries the emotional weight; explicit sentiment words are often translated imprecisely\n"
    "- Consider the philosophical/literary context of the source work\n"
    "Output final prediction as JSON.\n"
    "Output your final prediction as a JSON object."
)


DEFAULT_SYSTEM_PROMPT = (
    "你是一位中国古典文学与跨语言情感分析专家。\n"
    "你必须按序调用以下工具完成任务：\n"
    "1. classical_comprehension — 理解古文（中文文本时调用）\n"
    "2. imagery_extraction — 提取意象并映射情感内涵\n"
    "3. emotion_inference — 综合所有上下文，输出最终情感预测\n"
    "4. [Task3] cross_lingual_check — 检查中英预测一致性\n"
    "5. [Task3] divergence_probe — （如需）判断天然跨语言差异\n\n"
    "判定原则：\n"
    "- 哲学类文本：显性情感词不可信，重意象与哲学立场的隐含情感\n"
    "- 小说类文本：通过人物行为与叙事逻辑判断情感\n"
    "- 戏曲类文本：情感高度外化，直接跟随唱词表达\n"
    "- 卜筮类文本：词语高度象征，'吉凶'不等于 positive/negative\n\n"
    "最终必须以 JSON 格式输出预测结果。"
)


@dataclass
class SampleContext:
    book_context: str = ""
    genre_note: str = ""
    genre_prior_note: str = ""
    common_imageries: str = ""
    fewshot_text: str = ""


class ContextHolder:
    def __init__(self, ctx: SampleContext):
        self.ctx = ctx

    def update(self, ctx: SampleContext):
        self.ctx = ctx


def build_sample_context(source_book: str | None, fewshot_text: str = "") -> SampleContext:
    book = BOOK_KNOWLEDGE.get(source_book or "")
    if book:
        book_context = (
            f"【作品】{book.work_name_cn} ({book.work_name_en})\n"
            f"【时代】{book.era}\n【作者】{book.author}\n"
            f"【体裁】{book.genre.value}\n"
            f"【哲学立场】{book.philosophical_stance}\n"
            f"【情感基调】{book.emotional_tenor}\n"
            f"【常见意象】{', '.join(book.common_imageries)}\n"
            f"【标注要点】{book.sentiment_notes}"
        )
        common_imageries_str = ", ".join(book.common_imageries)
        genre = book.genre
    else:
        book_context = "【作品】未知"
        common_imageries_str = "未知"
        genre = Genre.NOVEL

    prior = GENRE_PRIORS.get(genre, GENRE_PRIORS[Genre.NOVEL])
    genre_note = (
        f"体裁: {genre.value}\n"
        f"情感表达特点: {prior.expressiveness}\n"
        f"显性情感词可信度比例: {prior.keyword_weight}\n"
        f"意象可信度比例: {prior.imagery_weight}\n"
        f"注意: {prior.note}"
    )
    genre_prior_note = (
        f"本段出自{genre.value}类文本。"
        f"情感表达特点: {prior.expressiveness}。{prior.note}"
    )
    return SampleContext(
        book_context=book_context,
        genre_note=genre_note,
        genre_prior_note=genre_prior_note,
        common_imageries=common_imageries_str,
        fewshot_text=fewshot_text,
    )


def _build_tools(llm: ChatOpenAI, holder: ContextHolder, is_pair: bool = False, lang: str = "zh"):
    tools = []

    if lang == "zh":
        @tool(
            "classical_comprehension",
            description="Analyze classical Chinese literary text. Produces modern paraphrase, literary devices, and emotional clues. Call FIRST for Chinese text.",
        )
        def classical_comprehension(text: str) -> str:
            ctx = holder.ctx
            return classical_comprehension_func(llm, text, ctx.book_context, ctx.genre_note)
        tools.append(classical_comprehension)

    @tool(
        "imagery_extraction",
        description="Extract imagery elements from text and map them to emotional connotations. Call AFTER classical_comprehension for Chinese, or FIRST for English.",
    )
    def imagery_extraction(text: str) -> str:
        ctx = holder.ctx
        return imagery_extraction_func(llm, text, ctx.book_context, ctx.common_imageries, ctx.genre_note, "")

    @tool(
        "emotion_inference",
        description="Make FINAL sentiment+emotion prediction. Returns structured JSON with label, point, and 7-dim emotion distribution. Call LAST.",
    )
    def emotion_inference(text: str) -> str:
        ctx = holder.ctx
        return emotion_inference_func(llm, text, ctx.book_context, ctx.genre_prior_note, ctx.fewshot_text, "", "", "")

    tools.extend([imagery_extraction, emotion_inference])

    if is_pair:
        @tool(
            "cross_lingual_check",
            description="Compare ZH and EN predictions for consistency. Pass the JSON outputs from emotion_inference for both languages.",
        )
        def cross_lingual_check(zh_result: str, en_result: str) -> str:
            ctx = holder.ctx
            return cross_lingual_check_func(llm, zh_result, en_result, ctx.book_context)

        @tool(
            "divergence_probe",
            description="Detect natural cross-lingual sentiment divergence. Call when translation may have altered emotional content.",
        )
        def divergence_probe(zh_text: str, en_text: str) -> str:
            ctx = holder.ctx
            _, signals = prefilter_pair(zh_text, en_text, "")
            trigger_signals = ", ".join(signals) if signals else "heuristic_override"
            return divergence_probe_func(llm, zh_text, en_text, ctx.book_context, trigger_signals)

        tools.extend([cross_lingual_check, divergence_probe])

    return tools


def build_user_message(holder: ContextHolder, text: str, is_pair: bool = False,
                       zh_text: str = "", en_text: str = "") -> str:
    ctx = holder.ctx
    parts = []

    if ctx.book_context:
        parts.append(f"## 作品背景\n{ctx.book_context}")

    if ctx.genre_prior_note:
        parts.append(f"## 体裁校准\n{ctx.genre_prior_note}")

    if ctx.fewshot_text:
        parts.append(f"## Few-Shot 示例\n{ctx.fewshot_text}")

    if is_pair:
        parts.append(f"## 待分析中英文本对\n中文: {zh_text}\n\n英文: {en_text}")
        parts.append("\n请分别分析中英两例文本的情感，最后调用 cross_lingual_check 检查一致性。")
    else:
        parts.append(f"## 待分析文本\n{text}")
        parts.append("\n请按顺序调用工具分析文本，最后以 JSON 输出预测。")

    return "\n\n".join(parts)


def extract_token_usage(result: dict) -> tuple[int, int]:
    input_tokens = 0
    output_tokens = 0
    for msg in result.get("messages", []):
        um = getattr(msg, "usage_metadata", None) or {}
        input_tokens += um.get("input_tokens", 0)
        output_tokens += um.get("output_tokens", 0)
    return input_tokens, output_tokens


def extract_final_answer(result: dict) -> str:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
            content = msg.content
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
                text = "".join(parts).strip()
                if text:
                    return text
    return ""

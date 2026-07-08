import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallRecord:
    tool_name: str
    duration_ms: float
    input_tokens: int
    output_tokens: int
    error: str = ""


@dataclass
class CostReport:
    total_duration_s: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    sample_count: int = 0

    def add_call(self, record: ToolCallRecord):
        self.tool_calls.append(record)
        self.total_input_tokens += record.input_tokens
        self.total_output_tokens += record.output_tokens

    def summary(self) -> dict:
        per_tool: dict[str, dict] = {}
        for rec in self.tool_calls:
            if rec.tool_name not in per_tool:
                per_tool[rec.tool_name] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_ms": 0, "errors": 0}
            t = per_tool[rec.tool_name]
            t["calls"] += 1
            t["input_tokens"] += rec.input_tokens
            t["output_tokens"] += rec.output_tokens
            t["total_ms"] += rec.duration_ms
            if rec.error:
                t["errors"] += 1

        return {
            "total_duration_s": round(self.total_duration_s, 2),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "sample_count": self.sample_count,
            "avg_tokens_per_sample": (
                (self.total_input_tokens + self.total_output_tokens) // max(self.sample_count, 1)
            ),
            "per_tool": {
                name: {
                    "calls": t["calls"],
                    "input_tokens": t["input_tokens"],
                    "output_tokens": t["output_tokens"],
                    "avg_ms": round(t["total_ms"] / max(t["calls"], 1), 1),
                    "errors": t["errors"],
                }
                for name, t in sorted(per_tool.items())
            },
        }


class CostTracker:
    def __init__(self):
        self.per_sample: list[CostReport] = []

    def start_sample(self) -> CostReport:
        report = CostReport()
        self.per_sample.append(report)
        return report

    def summary(self) -> dict:
        all_tool_calls: list[ToolCallRecord] = []
        for r in self.per_sample:
            all_tool_calls.extend(r.tool_calls)
        full = CostReport(
            total_duration_s=sum(r.total_duration_s for r in self.per_sample),
            total_input_tokens=sum(r.total_input_tokens for r in self.per_sample),
            total_output_tokens=sum(r.total_output_tokens for r in self.per_sample),
            sample_count=len(self.per_sample),
            tool_calls=all_tool_calls,
        )
        return full.summary()

    def estimate_cost(self, summary: dict, input_price_per_1m: float = 0.55,
                      output_price_per_1m: float = 2.19) -> dict:
        return {
            "estimated_cost_usd": round(
                summary["total_input_tokens"] / 1_000_000 * input_price_per_1m
                + summary["total_output_tokens"] / 1_000_000 * output_price_per_1m,
                4,
            ),
            "pricing_model": {
                "input_per_1m_tokens": input_price_per_1m,
                "output_per_1m_tokens": output_price_per_1m,
                "note": "DeepSeek V4 pricing (approximate, check official)",
            },
        }

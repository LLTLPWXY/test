"""
Comparison evaluation between Baseline and Agentic architectures.
Reads results.json from both baseline/output and agents/output, produces comparison report.
"""
import json
import os
import sys

BASELINE_RESULTS = os.path.join(
    os.path.dirname(__file__), "..", "baseline", "output", "results.json"
)
AGENTIC_RESULTS = os.path.join(os.path.dirname(__file__), "output", "results.json")


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_get(d: dict, *keys, default="N/A"):
    for k in keys:
        d = d.get(k, {})
        if not isinstance(d, dict):
            return d
    return d if d else default


def compare(baseline: dict, agentic: dict) -> str:
    b_tasks = baseline.get("tasks", {})
    a_tasks = agentic.get("tasks", {})

    lines = [
        "=" * 80,
        "Architecture Comparison: Baseline vs Agentic",
        "=" * 80,
        f"Baseline model: {baseline.get('model', '?')}",
        f"Agentic model:  {agentic.get('model', '?')}",
        f"Baseline arch:  {baseline.get('architecture', 'baseline')}",
        f"Agentic arch:   {agentic.get('architecture', 'LangChain-Agentic')}",
        "",
    ]

    all_task_keys = sorted(set(list(b_tasks.keys()) + list(a_tasks.keys())))
    for task_key in all_task_keys:
        b_score = safe_get(b_tasks, task_key, "score", default="N/A")
        a_score = safe_get(a_tasks, task_key, "score", default="N/A")
        lines.append(f"{task_key:20s} | Baseline: {str(b_score):>10s} | Agentic: {str(a_score):>10s}")

    lines.extend(["", "─" * 80, "Detailed Metrics", "─" * 80, ""])

    for task_key in all_task_keys:
        b = b_tasks.get(task_key, {})
        a = a_tasks.get(task_key, {})
        if not b or not a:
            continue
        lines.append(f"--- {task_key} ---")
        all_metrics = sorted(set(list(b.keys()) + list(a.keys())))
        for m in all_metrics:
            bv = b.get(m, "N/A")
            av = a.get(m, "N/A")
            if isinstance(bv, (int, float)) and isinstance(av, (int, float)):
                delta = av - bv
                arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
                lines.append(f"  {m:25s}: {bv:10.4f} → {av:10.4f}  ({arrow} {delta:+.4f})")
            else:
                lines.append(f"  {m:25s}: {str(bv):>10s} → {str(av):>10s}")
        lines.append("")

    return "\n".join(lines)


def main():
    if not os.path.exists(BASELINE_RESULTS):
        print(f"Baseline results not found: {BASELINE_RESULTS}")
    if not os.path.exists(AGENTIC_RESULTS):
        print(f"Agentic results not found: {AGENTIC_RESULTS}")

    if os.path.exists(BASELINE_RESULTS) and os.path.exists(AGENTIC_RESULTS):
        baseline = load_json(BASELINE_RESULTS)
        agentic = load_json(AGENTIC_RESULTS)
        report = compare(baseline, agentic)
        print(report)
        report_path = os.path.join(os.path.dirname(__file__), "output", "comparison_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nReport saved to {report_path}")
    else:
        print("Cannot produce comparison: missing results.json files.")


if __name__ == "__main__":
    main()

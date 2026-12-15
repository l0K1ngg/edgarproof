"""Before/after table for two generation result files (or a partial .progress.jsonl).

    python scripts/compare_generation.py eval/results/generation_local.json \
        eval/results/generation_local_v2.json [--md]
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

TYPES = ["single_hop", "multi_hop", "comparison", "numeric", "unanswerable"]


def load(path: str) -> list[dict[str, object]]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    rows: list[dict[str, object]] = json.loads(p.read_text())["per_question"]
    return rows


def cell(rows: list[dict[str, object]]) -> str:
    if not rows:
        return "n/a"
    ok = sum(int(str(r["correct"])) for r in rows)
    ab = sum(r["status"] == "abstained" for r in rows)
    return f"{ok}/{len(rows)} ({ok / len(rows):.0%}), {ab} abst."


def main() -> None:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    done = {str(r["id"]) for r in after}
    before = [r for r in before if str(r["id"]) in done]  # compare on the same questions
    print("| Type | n | Before (correct, abstained) | After (correct, abstained) |")
    print("| --- | ---: | --- | --- |")
    for t in [*TYPES, "all"]:
        b = [r for r in before if t in ("all", r["type"])]
        a = [r for r in after if t in ("all", r["type"])]
        print(f"| {t} | {len(a)} | {cell(b)} | {cell(a)} |")
    for label, rows in (("before", before), ("after", after)):
        ans = [r for r in rows if r["answerable"]]
        fa = sum(r["status"] == "abstained" for r in ans)
        lat = statistics.mean(float(str(r["latency_s"])) for r in rows)
        calls = statistics.mean(float(str(r["llm_calls"])) for r in rows)
        una = [r for r in rows if not r["answerable"]]
        ca = sum(r["status"] == "abstained" for r in una)
        print(
            f"{label}: false abstentions {fa}/{len(ans)}, correct abstentions {ca}/{len(una)}, "
            f"errors {sum(bool(r['error']) for r in rows)}, mean latency {lat:.0f}s, "
            f"mean LLM calls {calls:.1f}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()

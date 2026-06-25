"""Benchmark the rule-based vs LLM-backed extractor on the same gold set.

Runs both backends over the evaluation corpus and prints a side-by-side
precision / recall / F1 comparison, reusing the exact scoring from
``eval/evaluate.py``. The LLM backend is skipped (not failed) when
``ANTHROPIC_API_KEY`` is absent, so this is safe to run anywhere.

    python eval/benchmark.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnlonto import Pipeline  # noqa: E402
from evaluate import evaluate, load_gold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def score(backend: str, corpus_text: str, gold: set) -> dict | None:
    try:
        predicted = {t.key() for t in Pipeline(backend=backend).run(corpus_text).triples}
    except Exception as exc:  # noqa: BLE001 - report and skip, don't crash the run
        print(f"  [{backend}] skipped: {exc}")
        return None
    return evaluate(gold, predicted)


def main() -> int:
    gold, corpus_rel = load_gold(ROOT / "data/gold/gold_triples.json")
    corpus_text = (ROOT / corpus_rel).read_text(encoding="utf-8")

    print("=" * 64)
    print("Extractor Benchmark — rules vs LLM")
    print("=" * 64)

    rules = score("rules", corpus_text, gold)
    llm = score("llm", corpus_text, gold) if os.environ.get("ANTHROPIC_API_KEY") else None
    if llm is None and not os.environ.get("ANTHROPIC_API_KEY"):
        print("  [llm] skipped: ANTHROPIC_API_KEY not set")

    header = f"{'backend':<10}{'precision':>12}{'recall':>10}{'f1':>10}"
    print("-" * 64)
    print(header)
    print("-" * 64)
    for name, r in (("rules", rules), ("llm", llm)):
        if r is None:
            print(f"{name:<10}{'—':>12}{'—':>10}{'—':>10}")
        else:
            print(f"{name:<10}{r['precision']:>11.1%}{r['recall']:>10.1%}{r['f1']:>10.1%}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

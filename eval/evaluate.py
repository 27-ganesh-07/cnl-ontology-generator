"""Evaluate extraction quality against a human-annotated gold set.

Computes precision / recall / F1 on exact ``(subject, predicate, object)``
matches, plus a per-relation-type breakdown and a full error analysis
(false positives and false negatives). Run it with::

    python eval/evaluate.py

Exit code is non-zero if precision drops below ``--min-precision`` (default
0.80), so the evaluation doubles as a regression gate in CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

# Allow running as a plain script without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cnlonto import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_gold(path: Path) -> tuple[set[tuple[str, str, str]], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    gold = {tuple(t) for t in data["triples"]}
    corpus = data.get("corpus", "data/eval_corpus.txt")
    return gold, corpus


def evaluate(gold: set, predicted: set) -> dict:
    tp = gold & predicted
    fp = predicted - gold
    fn = gold - predicted
    precision = len(tp) / len(predicted) if predicted else 0.0
    recall = len(tp) / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": sorted(tp), "fp": sorted(fp), "fn": sorted(fn),
        "precision": precision, "recall": recall, "f1": f1,
    }


def per_relation(triples: set) -> dict:
    counts: dict[str, int] = defaultdict(int)
    for _s, p, _o in triples:
        counts[p] += 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the CNL extractor.")
    parser.add_argument("--gold", default=str(ROOT / "data/gold/gold_triples.json"))
    parser.add_argument("--min-precision", type=float, default=0.80)
    args = parser.parse_args(argv)

    gold, corpus_rel = load_gold(Path(args.gold))
    corpus_text = (ROOT / corpus_rel).read_text(encoding="utf-8")
    predicted = {t.key() for t in Pipeline().run(corpus_text).triples}

    r = evaluate(gold, predicted)

    print("=" * 60)
    print("CNL Ontology Generator — Extraction Evaluation")
    print("=" * 60)
    print(f"Corpus            : {corpus_rel}")
    print(f"Gold triples      : {len(gold)}")
    print(f"Predicted triples : {len(predicted)}")
    print(f"Distinct relations: {len(per_relation(gold))} (gold) / "
          f"{len(per_relation(predicted))} (predicted)")
    print("-" * 60)
    print(f"Precision : {r['precision']:.1%}  ({len(r['tp'])}/{len(predicted)})")
    print(f"Recall    : {r['recall']:.1%}  ({len(r['tp'])}/{len(gold)})")
    print(f"F1        : {r['f1']:.1%}")
    print("-" * 60)
    if r["fp"]:
        print(f"False positives ({len(r['fp'])}) — extracted but not in gold:")
        for s, p, o in r["fp"]:
            print(f"    ({s} -[{p}]-> {o})")
    if r["fn"]:
        print(f"False negatives ({len(r['fn'])}) — in gold but missed:")
        for s, p, o in r["fn"]:
            print(f"    ({s} -[{p}]-> {o})")
    print("-" * 60)
    print("Predicted relation-type distribution:")
    for rel, n in per_relation(predicted).items():
        print(f"    {rel:16s} {n}")
    print("=" * 60)

    if r["precision"] < args.min_precision:
        print(f"FAIL: precision {r['precision']:.1%} < "
              f"min {args.min_precision:.0%}", file=sys.stderr)
        return 1
    print(f"PASS: precision >= {args.min_precision:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

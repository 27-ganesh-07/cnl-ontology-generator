"""LLM-backed triple extractor (Claude) as a drop-in alternative to the rules.

This implements the same ``.extract(text) -> list[Triple]`` interface as
:class:`~cnlonto.extractor.TripleExtractor`, but delegates extraction to Claude
with **structured outputs** so the model is forced to return triples that match
the project's OWL relation schema exactly. It exists so the rule-based and
LLM-based approaches can be benchmarked head-to-head on the *same* evaluation
harness (see ``eval/benchmark.py``).

Why a hybrid at all? The rule-based extractor is high-precision on controlled
language but brittle on free-form prose (comparatives, multi-clause sentences,
implicit relations). An LLM trades determinism for coverage. Exposing both
behind one interface lets a caller pick per workload — and lets the README
report a real, measured comparison rather than hand-waving.

Requires the ``anthropic`` package and an ``ANTHROPIC_API_KEY`` in the
environment. The import is local so the default (rule-based) path never needs
the SDK installed.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

from .models import RelationType, Triple, normalize_term

MODEL = "claude-opus-4-8"

# The relation vocabulary handed to the model, kept in lockstep with the OWL
# mapping in cnlonto.ontology so the LLM output drives the same builder.
_RELATION_GUIDE = """\
- taxonomic       : "X is a (kind of) Y"            -> subClassOf
- instantiation   : "Rex is a dog" (named individual) -> rdf:type
- equivalence     : "X is also called / same as Y"  -> equivalentClass
- attribute       : "X is red" / "X has a colour"   -> datatype property (object is a literal value)
- part_whole      : "X has an engine"               -> has_part
- capability      : "X can fly"                      -> can_*
- object_property : "X chases Y" (any transitive verb)
- spatial         : "X lives in / is located in Y"
- composition     : "X is made of Y"                 -> made_of
- purpose         : "X is used for Y"                -> used_for
- disjoint        : "X is NOT a Y"                   -> disjointWith
"""

_SYSTEM = f"""\
You are an ontology-extraction engine. Given controlled natural language, \
extract every factual relation as a (subject, predicate, object) triple.

Rules:
- Normalise subject/object to lowercase singular lemmas (e.g. "Dogs" -> "dog", \
"four wheels" -> "wheel"). Use the surface name for proper nouns ("Rex" -> "rex").
- Choose relation_type from this vocabulary:
{_RELATION_GUIDE}
- predicate is a short snake_case label: is_a, instance_of, has_part, \
has_attribute, has_quality, can_fly, chase, made_of, used_for, located_in, \
disjoint_with, equivalent_to, etc.
- For negation ("a whale is not a fish") emit relation_type "disjoint" with \
predicate "disjoint_with". Never assert the positive form of a negated fact.
- For "X is faster than Y" style comparatives, emit predicate "faster_than" \
(object_property) to Y.
- Only extract facts actually stated. Do not invent relations.
- confidence in [0,1] reflects how certain the extraction is."""


class _LLMTriple(BaseModel):
    subject: str = Field(description="normalised subject term")
    predicate: str = Field(description="snake_case relation label")
    object: str = Field(description="normalised object term or literal value")
    relation_type: Literal[
        "taxonomic", "instantiation", "equivalence", "attribute", "part_whole",
        "capability", "object_property", "spatial", "composition", "purpose",
        "disjoint",
    ]
    confidence: float = Field(ge=0.0, le=1.0)


class _LLMTriples(BaseModel):
    triples: list[_LLMTriple]


class LLMExtractor:
    """Claude-backed extractor with the same surface as ``TripleExtractor``."""

    def __init__(self, model: str = MODEL, client=None) -> None:
        self.model = model
        self._client = client  # injectable for tests

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "The 'anthropic' package is required for the LLM backend. "
                    "Install it with: pip install anthropic"
                ) from exc
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set; required for the LLM backend."
                )
            self._client = anthropic.Anthropic()
        return self._client

    def extract(self, text: str) -> list[Triple]:
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=_SYSTEM,
            messages=[{"role": "user", "content": text}],
            output_format=_LLMTriples,
        )
        parsed: _LLMTriples = response.parsed_output
        return [self._to_triple(t) for t in parsed.triples if t.subject and t.object]

    @staticmethod
    def _to_triple(t: _LLMTriple) -> Triple:
        try:
            rel = RelationType(t.relation_type)
        except ValueError:  # pragma: no cover - schema constrains this
            rel = RelationType.OBJECT_PROPERTY
        literal = rel is RelationType.ATTRIBUTE
        subject = normalize_term(t.subject)
        obj = normalize_term(t.object) if not literal else normalize_term(t.object)
        return Triple(
            subject=subject,
            predicate=normalize_term(t.predicate),
            object=obj,
            relation_type=rel,
            confidence=t.confidence,
            subject_label=t.subject,
            object_label=t.object,
        )

"""High-level orchestration: text in, queryable ontology out.

This is the façade most callers (API, CLI, notebooks) should use. It wires the
:class:`~cnlonto.extractor.TripleExtractor`,
:class:`~cnlonto.ontology.OntologyBuilder` and
:class:`~cnlonto.query.QueryEngine` together and exposes a single
:class:`Ontology` result object.
"""

from __future__ import annotations

from dataclasses import dataclass

from .extractor import TripleExtractor
from .models import Triple
from .ontology import DEFAULT_BASE, OntologyBuilder
from .query import QueryEngine


@dataclass
class Ontology:
    """Result of running the pipeline over a document."""

    triples: list[Triple]
    builder: OntologyBuilder

    @property
    def query(self) -> QueryEngine:
        return QueryEngine(self.builder.graph, str(self.builder.ns))

    @property
    def reasoner(self):
        from .reasoning import Reasoner
        return Reasoner(self.builder.graph, str(self.builder.ns))

    def visualize(self, path: str) -> str:
        """Write a standalone interactive HTML graph; returns the path."""
        from .viz import to_html
        return to_html(self.builder.graph, path, str(self.builder.ns))

    @property
    def stats(self) -> dict:
        s = dict(self.builder.stats)
        s["triples"] = len(self.triples)
        s["relation_types"] = len({t.predicate for t in self.triples})
        return s

    def serialize(self, fmt: str = "turtle") -> str:
        return self.builder.serialize(fmt)

    def to_dict(self) -> dict:
        return {
            "stats": self.stats,
            "triples": [t.as_dict() for t in self.triples],
        }


class Pipeline:
    """End-to-end CNL -> ontology pipeline.

    The extraction backend is pluggable:

    * ``backend="rules"`` (default) uses the spaCy dependency-pattern extractor.
    * ``backend="llm"`` uses the Claude-backed :class:`LLMExtractor` (requires
      the ``anthropic`` package and ``ANTHROPIC_API_KEY``).

    Both backends emit the same ``Triple`` shape and feed the same OWL builder,
    so everything downstream (query, serialisation, evaluation) is identical.
    """

    def __init__(self, backend: str = "rules", *, nlp_model: str = "en_core_web_sm",
                 llm_model: str = "claude-opus-4-8", base: str = DEFAULT_BASE,
                 extractor=None) -> None:
        if extractor is not None:
            self.extractor = extractor
        elif backend == "llm":
            from .llm_extractor import LLMExtractor
            self.extractor = LLMExtractor(model=llm_model)
        elif backend == "rules":
            self.extractor = TripleExtractor(nlp_model)
        else:
            raise ValueError(f"Unknown backend '{backend}' (use 'rules' or 'llm')")
        self.backend = backend
        self.base = base

    def run(self, text: str) -> Ontology:
        triples = self.extractor.extract(text)
        builder = OntologyBuilder(self.base).add_triples(triples)
        return Ontology(triples=triples, builder=builder)

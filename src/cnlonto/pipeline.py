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
    """End-to-end CNL -> ontology pipeline."""

    def __init__(self, model: str = "en_core_web_sm", base: str = DEFAULT_BASE) -> None:
        self.extractor = TripleExtractor(model)
        self.base = base

    def run(self, text: str) -> Ontology:
        triples = self.extractor.extract(text)
        builder = OntologyBuilder(self.base).add_triples(triples)
        return Ontology(triples=triples, builder=builder)

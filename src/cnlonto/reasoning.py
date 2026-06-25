"""OWL/RDFS reasoning and consistency checking over a generated ontology.

Two capabilities:

* :meth:`Reasoner.materialize` runs an OWL-RL deductive closure (via ``owlrl``)
  so entailed facts become explicit — e.g. transitive ``subClassOf`` and
  inherited ``rdf:type`` are added to the graph.
* :meth:`Reasoner.check_consistency` detects logical contradictions introduced
  by the new ``owl:disjointWith`` axioms (from negation, e.g. "a whale is not a
  fish"): a class that ends up a subclass of two disjoint classes, or an
  individual that is an instance of two disjoint classes.

This pairs naturally with the Tier-1 negation handling: disjointness is only
useful if something actually checks it.
"""

from __future__ import annotations

from dataclasses import dataclass

from rdflib import BNode, Graph, RDF, RDFS, OWL

from .ontology import DEFAULT_BASE


@dataclass
class Violation:
    """A single detected inconsistency."""

    kind: str          # "class" or "individual"
    term: str          # the offending local name
    disjoint_a: str
    disjoint_b: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (f"{self.kind} '{self.term}' is in both disjoint classes "
                f"'{self.disjoint_a}' and '{self.disjoint_b}'")


class Reasoner:
    def __init__(self, graph: Graph, base: str = DEFAULT_BASE) -> None:
        self.graph = graph
        self.base = base

    def _local(self, uri) -> str:
        text = str(uri)
        return text[len(self.base):] if text.startswith(self.base) else text

    def _is_real_term(self, node) -> bool:
        """True for actual ontology entities, not closure artifacts.

        OWL-RL adds ``owl:Nothing`` as a subclass of everything, so a disjoint
        pair always "contains" it — that is vacuous, not a real contradiction.
        Restrict reporting to terms in our own namespace.
        """
        return not isinstance(node, BNode) and str(node).startswith(self.base)

    def materialize(self) -> Graph:
        """Return a copy of the graph with the OWL-RL closure materialised.

        The original graph is left untouched. ``owlrl`` is imported lazily so
        the dependency is only needed when reasoning is actually used.
        """
        import owlrl

        closed = Graph()
        for triple in self.graph:
            closed.add(triple)
        for prefix, ns in self.graph.namespaces():
            closed.bind(prefix, ns)
        owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(closed)
        return closed

    def inferred_count(self) -> int:
        """How many new triples the closure adds (a rough 'reasoning yield')."""
        return max(0, len(self.materialize()) - len(self.graph))

    def check_consistency(self, *, materialize: bool = True) -> list[Violation]:
        """Detect disjointness violations. Empty list == consistent."""
        g = self.materialize() if materialize else self.graph

        # Collect disjoint pairs (both orderings) as a set of frozensets.
        pairs = {frozenset((a, b)) for a, b in g.subject_objects(OWL.disjointWith)
                 if a != b}

        violations: list[Violation] = []
        for pair in pairs:
            a, b = tuple(pair)
            sub_a = set(g.transitive_subjects(RDFS.subClassOf, a))
            sub_b = set(g.transitive_subjects(RDFS.subClassOf, b))
            for cls in (sub_a & sub_b):
                if self._is_real_term(cls):
                    violations.append(Violation("class", self._local(cls),
                                                self._local(a), self._local(b)))
            inst_a = {s for c in sub_a for s in g.subjects(RDF.type, c)}
            inst_b = {s for c in sub_b for s in g.subjects(RDF.type, c)}
            for ind in (inst_a & inst_b):
                if self._is_real_term(ind):
                    violations.append(Violation("individual", self._local(ind),
                                                self._local(a), self._local(b)))
        return violations

    @property
    def is_consistent(self) -> bool:
        return not self.check_consistency()

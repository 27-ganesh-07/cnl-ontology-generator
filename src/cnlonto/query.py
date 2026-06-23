"""Query interface over a generated ontology.

Wraps an ``rdflib.Graph`` with both a raw SPARQL entry point and a set of
convenience methods that answer the questions you typically ask of a generated
taxonomy: superclasses, subclasses, instances, and outgoing relations. These
power the ``/query`` API endpoint and the CLI ``query`` command.
"""

from __future__ import annotations

from rdflib import Graph, RDF, RDFS, OWL, URIRef
from rdflib.namespace import Namespace

from .ontology import DEFAULT_BASE


class QueryEngine:
    """Convenience queries over an ontology graph."""

    def __init__(self, graph: Graph, base: str = DEFAULT_BASE) -> None:
        self.graph = graph
        self.ns = Namespace(base)

    # ------------------------------------------------------------------- raw
    def sparql(self, query: str) -> list[dict]:
        """Run a SPARQL query and return rows as plain dicts."""
        rows = []
        for row in self.graph.query(query):
            rows.append({str(var): self._fmt(val) for var, val in zip(row.labels, row)})
        return rows

    # --------------------------------------------------------- convenience
    def superclasses(self, term: str, *, transitive: bool = True) -> list[str]:
        """Direct (or all ancestral) superclasses of ``term``."""
        start = self.ns[term]
        prop = RDFS.subClassOf
        if transitive:
            return sorted({self._local(o) for o in self.graph.transitive_objects(start, prop)
                           if o != start})
        return sorted({self._local(o) for o in self.graph.objects(start, prop)})

    def subclasses(self, term: str, *, transitive: bool = True) -> list[str]:
        """Direct (or all descendant) subclasses of ``term``."""
        start = self.ns[term]
        prop = RDFS.subClassOf
        if transitive:
            return sorted({self._local(s) for s in self.graph.transitive_subjects(prop, start)
                           if s != start})
        return sorted({self._local(s) for s in self.graph.subjects(prop, start)})

    def instances(self, term: str) -> list[str]:
        """Named individuals that are (directly) of class ``term``."""
        cls = self.ns[term]
        return sorted({self._local(s) for s in self.graph.subjects(RDF.type, cls)})

    def relations(self, term: str) -> list[dict]:
        """All outgoing object/datatype relations from ``term``."""
        subj = self.ns[term]
        skip = {RDF.type, RDFS.subClassOf, RDFS.label, RDFS.comment, OWL.equivalentClass}
        out = []
        for p, o in self.graph.predicate_objects(subj):
            if p in skip:
                continue
            out.append({"predicate": self._local(p), "object": self._fmt(o)})
        return out

    def terms(self) -> list[str]:
        """All class and individual local names in the ontology."""
        names = set()
        for s in self.graph.subjects(RDF.type, OWL.Class):
            names.add(self._local(s))
        for s in self.graph.subjects(RDF.type, OWL.NamedIndividual):
            names.add(self._local(s))
        return sorted(names)

    # ------------------------------------------------------------- helpers
    def _local(self, uri) -> str:
        text = str(uri)
        base = str(self.ns)
        return text[len(base):] if text.startswith(base) else text

    def _fmt(self, val) -> str:
        return self._local(val) if isinstance(val, URIRef) else str(val)

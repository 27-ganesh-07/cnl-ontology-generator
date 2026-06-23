"""Map extracted triples onto an OWL/RDFS ontology using ``rdflib``.

Each :class:`~cnlonto.models.RelationType` is rendered with the most faithful
OWL construct:

============== ===========================================================
Relation       OWL / RDFS rendering
============== ===========================================================
TAXONOMIC      ``rdfs:subClassOf``
INSTANTIATION  ``rdf:type`` (object declared ``owl:Class``, subject ``owl:NamedIndividual``)
EQUIVALENCE    ``owl:equivalentClass``
ATTRIBUTE      ``owl:DatatypeProperty`` + literal value on the individual/class
PART_WHOLE     ``owl:ObjectProperty`` ``has_part`` between two classes
CAPABILITY     ``owl:ObjectProperty`` (``can_*``)
SPATIAL        ``owl:ObjectProperty`` (e.g. ``located_in``)
COMPOSITION    ``owl:ObjectProperty`` ``made_of``
PURPOSE        ``owl:ObjectProperty`` ``used_for``
OBJECT_PROPERTY generic ``owl:ObjectProperty`` named after the verb
============== ===========================================================

The builder also records ``rdfs:label`` for every term so the generated
ontology is human-readable, and tracks provenance (source sentence) via
``rdfs:comment``.
"""

from __future__ import annotations

from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, URIRef
from rdflib.namespace import XSD

from .models import LITERAL_RELATIONS, RelationType, Triple

DEFAULT_BASE = "http://example.org/cnlonto#"


class OntologyBuilder:
    """Accumulates triples into an in-memory RDF graph."""

    def __init__(self, base: str = DEFAULT_BASE) -> None:
        self.ns = Namespace(base)
        self.graph = Graph()
        self.graph.bind("onto", self.ns)
        self.graph.bind("owl", OWL)
        self.graph.bind("rdfs", RDFS)
        self._classes: set[str] = set()
        self._individuals: set[str] = set()
        self._properties: set[str] = set()

    # ------------------------------------------------------------------ build
    def add_triples(self, triples: list[Triple]) -> "OntologyBuilder":
        for t in triples:
            self.add_triple(t)
        return self

    def add_triple(self, t: Triple) -> None:
        handler = {
            RelationType.TAXONOMIC: self._add_taxonomic,
            RelationType.INSTANTIATION: self._add_instantiation,
            RelationType.EQUIVALENCE: self._add_equivalence,
            RelationType.ATTRIBUTE: self._add_attribute,
        }.get(t.relation_type, self._add_object_property)
        handler(t)

    # ----------------------------------------------------------- term helpers
    def _uri(self, name: str) -> URIRef:
        return self.ns[name]

    def _declare_class(self, name: str, label: str = "") -> URIRef:
        uri = self._uri(name)
        if name not in self._classes:
            self.graph.add((uri, RDF.type, OWL.Class))
            self.graph.add((uri, RDFS.label, Literal(label or name.replace("_", " "))))
            self._classes.add(name)
        return uri

    def _declare_individual(self, name: str, label: str = "") -> URIRef:
        uri = self._uri(name)
        if name not in self._individuals:
            self.graph.add((uri, RDF.type, OWL.NamedIndividual))
            self.graph.add((uri, RDFS.label, Literal(label or name.replace("_", " "))))
            self._individuals.add(name)
        return uri

    def _declare_property(self, name: str, prop_type: URIRef) -> URIRef:
        uri = self._uri(name)
        if name not in self._properties:
            self.graph.add((uri, RDF.type, prop_type))
            self.graph.add((uri, RDFS.label, Literal(name.replace("_", " "))))
            self._properties.add(name)
        return uri

    @staticmethod
    def _provenance(graph: Graph, subj: URIRef, sentence: str) -> None:
        if sentence:
            graph.add((subj, RDFS.comment, Literal(sentence)))

    # ------------------------------------------------------------- handlers
    def _add_taxonomic(self, t: Triple) -> None:
        sub = self._declare_class(t.subject, t.subject_label)
        sup = self._declare_class(t.object, t.object_label)
        self.graph.add((sub, RDFS.subClassOf, sup))

    def _add_instantiation(self, t: Triple) -> None:
        ind = self._declare_individual(t.subject, t.subject_label)
        cls = self._declare_class(t.object, t.object_label)
        self.graph.add((ind, RDF.type, cls))

    def _add_equivalence(self, t: Triple) -> None:
        a = self._declare_class(t.subject, t.subject_label)
        b = self._declare_class(t.object, t.object_label)
        self.graph.add((a, OWL.equivalentClass, b))

    def _add_attribute(self, t: Triple) -> None:
        subj = self._term_uri(t.subject, t.subject_label)
        prop = self._declare_property(t.predicate, OWL.DatatypeProperty)
        self.graph.add((subj, prop, Literal(t.object, datatype=XSD.string)))

    def _add_object_property(self, t: Triple) -> None:
        subj = self._declare_class(t.subject, t.subject_label)
        obj = self._declare_class(t.object, t.object_label)
        prop = self._declare_property(t.predicate, OWL.ObjectProperty)
        self.graph.add((subj, prop, obj))

    def _term_uri(self, name: str, label: str) -> URIRef:
        """Return the existing URI for a term, declaring it as a class if new."""
        if name in self._individuals:
            return self._uri(name)
        return self._declare_class(name, label)

    # ------------------------------------------------------------- accessors
    def serialize(self, fmt: str = "turtle") -> str:
        """Serialise the ontology (``turtle``, ``xml`` for OWL/RDF-XML, ``json-ld``)."""
        return self.graph.serialize(format=fmt)

    @property
    def stats(self) -> dict:
        return {
            "classes": len(self._classes),
            "individuals": len(self._individuals),
            "properties": len(self._properties),
            "axioms": len(self.graph),
        }

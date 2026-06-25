"""Render a generated ontology as a standalone interactive HTML graph.

Uses ``pyvis`` to produce a self-contained file (CSS/JS inlined) that opens in
any browser — classes, individuals, and the relations between them, colour-coded
by node kind and edge type. Blank nodes (union/restriction helpers) are skipped
to keep the visual readable; the Turtle export remains the lossless view.
"""

from __future__ import annotations

from rdflib import Graph, BNode, RDF, RDFS, OWL, URIRef

from .ontology import DEFAULT_BASE

_CLASS_COLOR = "#4C9AFF"
_INDIVIDUAL_COLOR = "#FF8B00"
_EDGE_STYLES = {
    "subClassOf": ("is a", "#36B37E"),
    "type": ("instance of", "#FF8B00"),
    "equivalentClass": ("≡", "#6554C0"),
    "disjointWith": ("≠ (disjoint)", "#FF5630"),
}


def _local(uri, base: str) -> str:
    text = str(uri)
    return text[len(base):] if text.startswith(base) else text


def build_network(graph: Graph, base: str = DEFAULT_BASE):
    """Build and return a configured ``pyvis.network.Network`` for ``graph``."""
    from pyvis.network import Network

    net = Network(height="750px", width="100%", directed=True,
                  cdn_resources="in_line", notebook=False)
    net.barnes_hut(spring_length=160)

    individuals = set(graph.subjects(RDF.type, OWL.NamedIndividual))
    classes = set(graph.subjects(RDF.type, OWL.Class))

    def label(uri):
        lbl = next(graph.objects(uri, RDFS.label), None)
        return str(lbl) if lbl else _local(uri, base)

    def add_node(uri):
        if isinstance(uri, BNode) or not isinstance(uri, URIRef):
            return False
        is_ind = uri in individuals
        net.add_node(str(uri), label=label(uri),
                     color=_INDIVIDUAL_COLOR if is_ind else _CLASS_COLOR,
                     shape="dot" if not is_ind else "diamond")
        return True

    for uri in classes | individuals:
        add_node(uri)

    def edge(s, o, text, color, dashed=False):
        if isinstance(s, BNode) or isinstance(o, BNode):
            return
        if not isinstance(s, URIRef) or not isinstance(o, URIRef):
            return
        add_node(s)
        add_node(o)
        net.add_edge(str(s), str(o), label=text, color=color, dashes=dashed)

    for s, o in graph.subject_objects(RDFS.subClassOf):
        edge(s, o, *_EDGE_STYLES["subClassOf"])
    for s, o in graph.subject_objects(OWL.equivalentClass):
        edge(s, o, *_EDGE_STYLES["equivalentClass"], dashed=True)
    for s, o in graph.subject_objects(OWL.disjointWith):
        edge(s, o, *_EDGE_STYLES["disjointWith"], dashed=True)
    for s, o in graph.subject_objects(RDF.type):
        if o in classes:  # individual -> its class
            edge(s, o, *_EDGE_STYLES["type"])

    # Object properties: any predicate that is declared an owl:ObjectProperty.
    obj_props = set(graph.subjects(RDF.type, OWL.ObjectProperty))
    for prop in obj_props:
        pname = label(prop)
        for s, o in graph.subject_objects(prop):
            edge(s, o, pname, "#8993A4")

    return net


def to_html(graph: Graph, path: str, base: str = DEFAULT_BASE) -> str:
    """Write a standalone interactive HTML visualisation to ``path``."""
    net = build_network(graph, base)
    html = net.generate_html(notebook=False)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path

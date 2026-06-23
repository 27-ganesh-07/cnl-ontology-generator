"""Tests for the OWL/RDFS mapping in OntologyBuilder."""

from rdflib import RDF, RDFS, OWL

from cnlonto import OntologyBuilder, RelationType, Triple
from cnlonto.ontology import DEFAULT_BASE


def _ns(name):
    from rdflib import URIRef
    return URIRef(DEFAULT_BASE + name)


def test_taxonomic_maps_to_subclassof():
    b = OntologyBuilder().add_triples(
        [Triple("dog", "is_a", "animal", RelationType.TAXONOMIC)]
    )
    assert (_ns("dog"), RDFS.subClassOf, _ns("animal")) in b.graph
    assert (_ns("dog"), RDF.type, OWL.Class) in b.graph


def test_instantiation_maps_to_rdf_type():
    b = OntologyBuilder().add_triples(
        [Triple("rex", "instance_of", "dog", RelationType.INSTANTIATION)]
    )
    assert (_ns("rex"), RDF.type, _ns("dog")) in b.graph
    assert (_ns("rex"), RDF.type, OWL.NamedIndividual) in b.graph


def test_equivalence_maps_to_equivalentclass():
    b = OntologyBuilder().add_triples(
        [Triple("car", "equivalent_to", "automobile", RelationType.EQUIVALENCE)]
    )
    assert (_ns("car"), OWL.equivalentClass, _ns("automobile")) in b.graph


def test_attribute_creates_datatype_property_and_literal():
    b = OntologyBuilder().add_triples(
        [Triple("car", "has_attribute", "colour", RelationType.ATTRIBUTE)]
    )
    assert (_ns("has_attribute"), RDF.type, OWL.DatatypeProperty) in b.graph
    # Object stored as a literal, not a URI.
    objs = list(b.graph.objects(_ns("car"), _ns("has_attribute")))
    assert objs and str(objs[0]) == "colour"


def test_object_property_links_two_classes():
    b = OntologyBuilder().add_triples(
        [Triple("dog", "chase", "cat", RelationType.OBJECT_PROPERTY)]
    )
    assert (_ns("chase"), RDF.type, OWL.ObjectProperty) in b.graph
    assert (_ns("dog"), _ns("chase"), _ns("cat")) in b.graph


def test_labels_are_recorded():
    b = OntologyBuilder().add_triples(
        [Triple("sports_car", "is_a", "vehicle", RelationType.TAXONOMIC,
                subject_label="sports car")]
    )
    labels = set(b.graph.objects(_ns("sports_car"), RDFS.label))
    assert any(str(x) == "sports car" for x in labels)


def test_serialize_turtle_and_xml():
    b = OntologyBuilder().add_triples(
        [Triple("dog", "is_a", "animal", RelationType.TAXONOMIC)]
    )
    assert "subClassOf" in b.serialize("turtle")
    assert "<rdf:RDF" in b.serialize("xml")


def test_stats():
    b = OntologyBuilder().add_triples([
        Triple("dog", "is_a", "animal", RelationType.TAXONOMIC),
        Triple("rex", "instance_of", "dog", RelationType.INSTANTIATION),
        Triple("dog", "chase", "cat", RelationType.OBJECT_PROPERTY),
    ])
    s = b.stats
    assert s["classes"] >= 3 and s["individuals"] == 1 and s["properties"] == 1

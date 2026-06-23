"""Tests for the query engine and the end-to-end pipeline."""

import pytest

from cnlonto import Pipeline

CORPUS = (
    "A poodle is a dog. A dog is a mammal. A mammal is an animal. "
    "Rex is a poodle. A dog has a tail. A dog can bark."
)


@pytest.fixture(scope="module")
def onto():
    return Pipeline().run(CORPUS)


def test_transitive_superclasses(onto):
    sup = onto.query.superclasses("poodle", transitive=True)
    assert {"dog", "mammal", "animal"} <= set(sup)


def test_direct_superclasses(onto):
    assert onto.query.superclasses("poodle", transitive=False) == ["dog"]


def test_transitive_subclasses(onto):
    sub = onto.query.subclasses("animal", transitive=True)
    assert {"mammal", "dog", "poodle"} <= set(sub)


def test_instances(onto):
    assert "rex" in onto.query.instances("poodle")


def test_relations(onto):
    preds = {r["predicate"] for r in onto.query.relations("dog")}
    assert "has_part" in preds and "can" in preds


def test_terms_lists_classes_and_individuals(onto):
    terms = onto.query.terms()
    assert "dog" in terms and "rex" in terms


def test_sparql(onto):
    rows = onto.query.sparql(
        "SELECT ?s WHERE { ?s a <http://www.w3.org/2002/07/owl#NamedIndividual> }"
    )
    assert any(r["s"] == "rex" for r in rows)


def test_stats_counts_relation_types(onto):
    assert onto.stats["relation_types"] >= 3
    assert onto.stats["triples"] >= 5


def test_serialize_roundtrip(onto):
    ttl = onto.serialize("turtle")
    assert "poodle" in ttl and "subClassOf" in ttl

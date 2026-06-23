"""Tests for the FastAPI service."""

import pytest
from fastapi.testclient import TestClient

from cnlonto.api import app

client = TestClient(app)

TEXT = "A poodle is a dog. A dog is an animal. Rex is a poodle. A dog has a tail."


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_extract():
    r = client.post("/extract", json={"text": TEXT})
    body = r.json()
    assert r.status_code == 200
    assert body["stats"]["triples"] >= 3
    assert any(t["predicate"] == "is_a" for t in body["triples"])


def test_ontology_turtle():
    r = client.post("/ontology", json={"text": TEXT, "format": "turtle"})
    assert r.status_code == 200
    assert "subClassOf" in r.json()["ontology"]


def test_query_superclasses_transitive():
    r = client.post("/query", json={
        "text": TEXT, "kind": "superclasses", "term": "poodle", "transitive": True,
    })
    assert set(r.json()["result"]) >= {"dog", "animal"}


def test_query_terms_needs_no_term():
    r = client.post("/query", json={"text": TEXT, "kind": "terms"})
    assert r.status_code == 200 and "dog" in r.json()["result"]


def test_query_missing_term_is_422():
    r = client.post("/query", json={"text": TEXT, "kind": "superclasses"})
    assert r.status_code == 422


def test_sparql_endpoint():
    r = client.post("/sparql", json={
        "text": TEXT,
        "query": "SELECT ?s WHERE { ?s a <http://www.w3.org/2002/07/owl#Class> }",
    })
    assert r.status_code == 200 and r.json()["count"] >= 1


def test_invalid_sparql_is_400():
    r = client.post("/sparql", json={"text": TEXT, "query": "NOT SPARQL"})
    assert r.status_code == 400

"""Tests for the LLM-backed extractor using an injected fake client.

These never hit the network or require an API key — they verify the
mapping from the model's structured output to Triple objects and the
end-to-end wiring through Pipeline(backend=..., extractor=...).
"""

from types import SimpleNamespace

from cnlonto import Pipeline, RelationType
from cnlonto.llm_extractor import LLMExtractor, _LLMTriple, _LLMTriples


class FakeMessages:
    def __init__(self, triples):
        self._triples = triples
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(parsed_output=_LLMTriples(triples=self._triples))


class FakeClient:
    def __init__(self, triples):
        self.messages = FakeMessages(triples)


def _extractor(triples):
    return LLMExtractor(client=FakeClient(triples))


def test_maps_structured_output_to_triples():
    # The model returns singular lemmas; normalize_term lowercases + snake_cases.
    ex = _extractor([
        _LLMTriple(subject="Sports Car", predicate="is_a", object="Vehicle",
                   relation_type="taxonomic", confidence=0.97),
    ])
    triples = ex.extract("A sports car is a vehicle.")
    assert len(triples) == 1
    t = triples[0]
    assert t.subject == "sports_car" and t.object == "vehicle"  # normalised
    assert t.relation_type is RelationType.TAXONOMIC
    assert t.subject_label == "Sports Car"  # surface form preserved


def test_negation_maps_to_disjoint():
    ex = _extractor([
        _LLMTriple(subject="whale", predicate="disjoint_with", object="fish",
                   relation_type="disjoint", confidence=0.9),
    ])
    t = ex.extract("A whale is not a fish.")[0]
    assert t.relation_type is RelationType.DISJOINT
    assert t.predicate == "disjoint_with"


def test_empty_terms_are_dropped():
    ex = _extractor([
        _LLMTriple(subject="", predicate="is_a", object="animal",
                   relation_type="taxonomic", confidence=0.5),
        _LLMTriple(subject="cat", predicate="is_a", object="animal",
                   relation_type="taxonomic", confidence=0.9),
    ])
    triples = ex.extract("...")
    assert [t.subject for t in triples] == ["cat"]


def test_pipeline_accepts_injected_extractor_and_builds_owl():
    ex = _extractor([
        _LLMTriple(subject="poodle", predicate="is_a", object="dog",
                   relation_type="taxonomic", confidence=0.95),
        _LLMTriple(subject="dog", predicate="is_a", object="animal",
                   relation_type="taxonomic", confidence=0.95),
    ])
    onto = Pipeline(extractor=ex).run("A poodle is a dog. A dog is an animal.")
    assert set(onto.query.superclasses("poodle")) >= {"dog", "animal"}
    assert "subClassOf" in onto.serialize("turtle")


def test_request_uses_opus_model_and_structured_output():
    ex = _extractor([])
    ex.extract("anything")
    call = ex.client.messages.calls[0]
    assert call["model"] == "claude-opus-4-8"
    assert call["output_format"] is _LLMTriples
    assert call["thinking"] == {"type": "adaptive"}

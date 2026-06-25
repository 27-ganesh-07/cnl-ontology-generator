"""Tests for the rule-based triple extractor, one per relation family."""

import pytest

from cnlonto import RelationType, TripleExtractor


@pytest.fixture(scope="module")
def ex() -> TripleExtractor:
    return TripleExtractor()


def _find(triples, subject, predicate):
    return [t for t in triples if t.subject == subject and t.predicate == predicate]


def test_taxonomic(ex):
    triples = ex.extract("A dog is an animal.")
    matches = _find(triples, "dog", "is_a")
    assert matches and matches[0].object == "animal"
    assert matches[0].relation_type is RelationType.TAXONOMIC


def test_instantiation_uses_proper_noun(ex):
    triples = ex.extract("Rex is a dog.")
    matches = _find(triples, "rex", "instance_of")
    assert matches and matches[0].object == "dog"
    assert matches[0].relation_type is RelationType.INSTANTIATION


def test_predicate_noun_mistagged_as_adjective_is_taxonomic(ex):
    # The small model tags "mammal" as ADJ; we must still read it as taxonomy.
    triples = ex.extract("A dog is a mammal.")
    assert _find(triples, "dog", "is_a")
    assert not _find(triples, "dog", "has_quality")


def test_part_whole_vs_attribute(ex):
    triples = ex.extract("A car has an engine. A car has a colour.")
    assert _find(triples, "car", "has_part")[0].object == "engine"
    attr = _find(triples, "car", "has_attribute")
    assert attr and attr[0].relation_type is RelationType.ATTRIBUTE


def test_capability(ex):
    triples = ex.extract("A bird can fly.")
    m = _find(triples, "bird", "can")
    assert m and m[0].object == "fly"
    assert m[0].relation_type is RelationType.CAPABILITY


def test_object_property(ex):
    triples = ex.extract("A dog chases a cat.")
    assert _find(triples, "dog", "chase")[0].object == "cat"


def test_spatial_and_composition_and_purpose(ex):
    triples = ex.extract(
        "A cat lives in a house. A wheel is made of rubber. A knife is used for cutting."
    )
    assert _find(triples, "cat", "live_in")[0].object == "house"
    assert _find(triples, "wheel", "made_of")[0].object == "rubber"
    assert _find(triples, "knife", "used_for")[0].object == "cut"


def test_equivalence(ex):
    triples = ex.extract("A car is also called an automobile.")
    m = _find(triples, "car", "equivalent_to")
    assert m and m[0].object == "automobile"


def test_conjunction_subject_and_object(ex):
    triples = ex.extract("Dogs and cats are pets. A smartphone has a camera and a screen.")
    assert _find(triples, "dog", "is_a") and _find(triples, "cat", "is_a")
    parts = {t.object for t in _find(triples, "smartphone", "has_part")}
    assert {"camera", "screen"} <= parts


def test_relative_clause_resolves_antecedent(ex):
    triples = ex.extract("A bird is an animal that lays eggs.")
    # Subject of the relative clause resolves to the modified noun, not "that".
    assert _find(triples, "animal", "lay")
    assert not any(t.subject == "that" for t in triples)


def test_compound_noun_kept(ex):
    triples = ex.extract("A sports car is a vehicle.")
    assert _find(triples, "sports_car", "is_a")


def test_kind_of_redirection(ex):
    triples = ex.extract("A dog is a kind of animal.")
    assert _find(triples, "dog", "is_a")[0].object == "animal"


def test_dedup_keeps_highest_confidence(ex):
    triples = ex.extract("A dog is an animal. A dog is an animal.")
    assert len(_find(triples, "dog", "is_a")) == 1


# --- v2: correctness ---

def test_negation_emits_disjoint_not_positive(ex):
    triples = ex.extract("A whale is not a fish.")
    assert _find(triples, "whale", "disjoint_with")[0].relation_type is RelationType.DISJOINT
    assert not _find(triples, "whale", "is_a")


def test_negated_capability_asserts_nothing(ex):
    assert ex.extract("Penguins cannot fly.") == []


def test_quantifier_no_is_negation(ex):
    # "No reptile is warm-blooded" must not assert a positive attribute.
    triples = ex.extract("No reptile is warm-blooded.")
    assert not [t for t in triples if t.predicate == "has_quality"]


def test_or_disjunction_is_union(ex):
    t = ex.extract("A pet is a dog or a cat.")
    union = [x for x in t if x.relation_type is RelationType.UNION]
    assert union and set(union[0].object.split("|")) == {"dog", "cat"}


def test_coreference_resolves_pronoun_subject(ex):
    triples = ex.extract("A dog is an animal. It has a tail.")
    assert _find(triples, "dog", "has_part")
    assert not any(t.subject == "it" for t in triples)


# --- v2: fidelity ---

def test_cardinality_captured(ex):
    t = _find(ex.extract("A car has four wheels."), "car", "has_part")[0]
    assert t.cardinality == 4


def test_object_side_adjective(ex):
    triples = ex.extract("A lion is a large carnivore.")
    assert _find(triples, "lion", "is_a")[0].object == "carnivore"
    quals = {t.object for t in _find(triples, "lion", "has_quality")}
    assert "large" in quals


def test_appositive(ex):
    triples = ex.extract("Rex, a poodle, is a dog.")
    objs = {t.object for t in _find(triples, "rex", "instance_of")}
    assert {"dog", "poodle"} <= objs


def test_are_the_same_is_equivalence(ex):
    t = ex.extract("A car and an automobile are the same thing.")
    eq = [x for x in t if x.relation_type is RelationType.EQUIVALENCE]
    assert eq and {eq[0].subject, eq[0].object} == {"car", "automobile"}

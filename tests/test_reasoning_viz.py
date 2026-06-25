"""Tests for OWL reasoning, consistency checking, and HTML visualization."""

from cnlonto import Pipeline


def test_materialization_adds_inferred_triples():
    onto = Pipeline().run("A poodle is a dog. A dog is a mammal. A mammal is an animal.")
    assert onto.reasoner.inferred_count() > 0


def test_consistent_ontology_reports_consistent():
    onto = Pipeline().run("A poodle is a dog. A dog is a mammal. Rex is a poodle.")
    assert onto.reasoner.is_consistent
    assert onto.reasoner.check_consistency() == []


def test_disjoint_violation_detected_for_class():
    # shark ends up a subclass of two disjoint classes.
    onto = Pipeline().run("A shark is a fish. A shark is a mammal. A fish is not a mammal.")
    violations = onto.reasoner.check_consistency()
    assert any(v.kind == "class" and v.term == "shark" for v in violations)
    assert not onto.reasoner.is_consistent


def test_consistency_ignores_owl_nothing_artifact():
    # OWL-RL closure makes owl:Nothing a subclass of everything; it must not
    # be reported as a violation term.
    onto = Pipeline().run("A shark is a fish. A shark is a mammal. A fish is not a mammal.")
    terms = {v.term for v in onto.reasoner.check_consistency()}
    assert all("Nothing" not in t for t in terms)


def test_visualize_writes_self_contained_html(tmp_path):
    onto = Pipeline().run("A poodle is a dog. A dog is an animal. Rex is a poodle.")
    out = tmp_path / "graph.html"
    onto.visualize(str(out))
    html = out.read_text(encoding="utf-8")
    assert "vis-network" in html.lower()
    # No external CDN dependency — assets are inlined.
    assert "unpkg.com" not in html and "cdnjs" not in html
    # Nodes for the concepts are present.
    assert "poodle" in html and "rex" in html

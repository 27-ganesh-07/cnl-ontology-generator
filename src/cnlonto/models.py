"""Core data structures shared across the pipeline.

A :class:`Triple` is the atomic unit produced by the extractor: a
``(subject, predicate, object)`` statement annotated with the *kind* of
relation it represents and a confidence score. The ontology builder later
maps each :class:`RelationType` onto the appropriate OWL/RDFS construct.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RelationType(str, Enum):
    """Semantic category of an extracted relation.

    The category determines how a triple is rendered in OWL. For example a
    ``TAXONOMIC`` triple becomes ``rdfs:subClassOf`` while ``INSTANTIATION``
    becomes ``rdf:type``.
    """

    TAXONOMIC = "taxonomic"          # X is a (kind of) Y        -> rdfs:subClassOf
    INSTANTIATION = "instantiation"  # Rex is a dog              -> rdf:type
    EQUIVALENCE = "equivalence"      # a car is also an auto     -> owl:equivalentClass
    ATTRIBUTE = "attribute"          # the car is red / has colour -> owl:DatatypeProperty
    PART_WHOLE = "part_whole"        # a car has an engine       -> owl:ObjectProperty (has_part)
    CAPABILITY = "capability"        # a bird can fly            -> owl:ObjectProperty (can_fly)
    OBJECT_PROPERTY = "object_property"  # a dog chases a cat    -> owl:ObjectProperty (chases)
    SPATIAL = "spatial"              # a cat lives in a house    -> owl:ObjectProperty (lives_in)
    COMPOSITION = "composition"      # a wheel is made of rubber -> owl:ObjectProperty (made_of)
    PURPOSE = "purpose"              # a knife is used for cutting -> owl:ObjectProperty (used_for)
    DISJOINT = "disjoint"            # a whale is not a fish     -> owl:disjointWith
    UNION = "union"                  # a pet is a dog or a cat   -> rdfs:subClassOf owl:unionOf


# Relation types whose object is a literal/value rather than another concept.
LITERAL_RELATIONS = {RelationType.ATTRIBUTE}


def normalize_term(text: str) -> str:
    """Normalise a surface form into a stable identifier fragment.

    ``"Sports Cars"`` -> ``"sports_car"`` style is *not* applied here (we keep
    the lemma supplied by the caller); we only lower-case, collapse whitespace
    and strip characters that are illegal in an IRI local name.
    """

    text = text.strip().lower()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    return text.strip("_")


@dataclass(frozen=True)
class Triple:
    """A single extracted statement.

    Attributes:
        subject: Normalised subject term (the local name used in the IRI).
        predicate: Normalised relation label, e.g. ``"is_a"`` or ``"chases"``.
        object: Normalised object term (a concept name, or a literal value for
            attribute relations).
        relation_type: Semantic category driving the OWL mapping.
        confidence: Heuristic confidence in ``[0, 1]``.
        sentence: The source sentence the triple was extracted from.
        subject_label / object_label: Human-readable surface forms.
        cardinality: Optional integer count ("four wheels" -> 4), rendered as an
            OWL cardinality restriction by the builder.
    """

    subject: str
    predicate: str
    object: str
    relation_type: RelationType
    confidence: float = 1.0
    sentence: str = ""
    subject_label: str = ""
    object_label: str = ""
    cardinality: Optional[int] = None

    def key(self) -> tuple[str, str, str]:
        """Identity used for de-duplication and evaluation matching."""
        return (self.subject, self.predicate, self.object)

    def as_dict(self) -> dict:
        d = {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "relation_type": self.relation_type.value,
            "confidence": round(self.confidence, 3),
            "sentence": self.sentence,
            "subject_label": self.subject_label or self.subject,
            "object_label": self.object_label or self.object,
        }
        if self.cardinality is not None:
            d["cardinality"] = self.cardinality
        return d

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"({self.subject} -[{self.predicate}]-> {self.object})"


@dataclass
class Concept:
    """A class or individual discovered while extracting triples."""

    name: str
    label: str = ""
    is_individual: bool = False
    aliases: set[str] = field(default_factory=set)

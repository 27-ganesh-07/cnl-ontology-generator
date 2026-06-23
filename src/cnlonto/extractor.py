"""Rule-based triple extraction over spaCy dependency parses.

The extractor walks each sentence's dependency tree and matches a family of
linguistic patterns, emitting :class:`Triple` objects. Patterns are grouped by
the syntactic construction they key off:

* **Copular** (``X is a Y`` / ``X is red``)      -> taxonomy, instantiation,
  equivalence, adjectival attributes
* **Possessive** (``X has Y``)                   -> part-whole / attribute
* **Modal** (``X can fly``)                      -> capability
* **Transitive verb** (``X chases Y``)           -> object property
* **Prepositional / passive** (``X lives in Y``, -> spatial, composition,
  ``X is made of Y``, ``X is used for Y``)          purpose, generic relations

The design favours *precision over recall*: each pattern is conservative and
attaches a calibrated confidence, which is what you want for a controlled
natural language (CNL) source where sentences are well-formed.
"""

from __future__ import annotations

from typing import Iterable

from spacy.tokens import Span, Token

from .models import RelationType, Triple, normalize_term
from .nlp import get_nlp

# Possessive heads that introduce part-whole vs attribute relations.
_HAVE_LEMMAS = {"have", "possess", "contain", "include"}
# Object nouns that read as data attributes rather than physical parts.
_ATTRIBUTE_NOUNS = {
    "colour", "color", "size", "shape", "weight", "height", "length", "width",
    "price", "cost", "age", "name", "speed", "temperature", "value", "mass",
    "duration", "volume", "density", "capacity",
}
# Light-verb / nominal heads that signal "is a kind of Y".
_KIND_NOUNS = {"kind", "type", "sort", "form", "class", "category", "species"}
_SPATIAL_PREPS = {
    "in", "on", "at", "near", "inside", "within", "above", "below",
    "under", "beside", "around",
}


class TripleExtractor:
    """Extracts :class:`Triple` objects from raw text."""

    def __init__(self, model: str = "en_core_web_sm") -> None:
        self.nlp = get_nlp(model)

    # ------------------------------------------------------------------ public
    def extract(self, text: str) -> list[Triple]:
        """Return de-duplicated triples extracted from ``text``."""
        doc = self.nlp(text)
        triples: list[Triple] = []
        for sent in doc.sents:
            triples.extend(self._extract_sentence(sent))
        return _dedupe(triples)

    # ----------------------------------------------------------- term helpers
    @staticmethod
    def _phrase_tokens(token: Token) -> list[Token]:
        """Token + any ``compound`` modifiers, in surface order."""
        comps = [c for c in token.lefts if c.dep_ == "compound"]
        return sorted([*comps, token], key=lambda t: t.i)

    @classmethod
    def _concept(cls, token: Token) -> tuple[str, str]:
        """Return ``(local_name, surface_label)`` for a head token.

        The head is lemmatised (so ``cars`` and ``car`` unify) while compound
        modifiers keep their surface form (``sports_car``).
        """
        toks = cls._phrase_tokens(token)
        # Lemmatise the common-noun head (cars -> car) but preserve the surface
        # form of proper-noun individuals (the name "Whiskers" must not collapse
        # onto the part "whisker").
        head_form = token.text if cls._is_individual(token) else token.lemma_
        words = [(head_form if t is token else t.text) for t in toks]
        name = normalize_term("_".join(w.lower() for w in words))
        label = " ".join(t.text for t in toks)
        return name, label

    @staticmethod
    def _is_individual(token: Token) -> bool:
        """Heuristic: proper nouns / named entities are individuals."""
        if token.pos_ == "PROPN":
            return True
        named = {"PERSON", "ORG", "GPE", "FAC", "PRODUCT", "WORK_OF_ART", "LOC"}
        return token.ent_type_ in named

    @staticmethod
    def _expand_conjuncts(token: Token) -> list[Token]:
        """``token`` plus anything coordinated with it (``A and B``)."""
        out = [token]
        for c in token.conjuncts:
            if c not in out:
                out.append(c)
        return out

    @staticmethod
    def _is_relative_pronoun(token: Token) -> bool:
        return token.tag_ in {"WDT", "WP"} or token.lower_ in {"that", "which", "who", "whom"}

    def _subjects(self, verb: Token) -> list[Token]:
        """Subjects of ``verb``, resolving relative pronouns to their antecedent.

        In "an animal that lays eggs" the subject of *lays* is the relative
        pronoun *that*; we substitute the noun the relative clause modifies
        (``verb.head``) so the triple reads ``(animal, lay, egg)`` rather than
        the meaningless ``(that, lay, egg)``.
        """
        subs: list[Token] = []
        for child in verb.children:
            if child.dep_ in {"nsubj", "nsubjpass"}:
                if self._is_relative_pronoun(child) and verb.dep_ == "relcl":
                    subs.extend(self._expand_conjuncts(verb.head))
                else:
                    subs.extend(self._expand_conjuncts(child))
        return subs

    def _objects(self, verb: Token, deps: Iterable[str]) -> list[Token]:
        objs: list[Token] = []
        for child in verb.children:
            if child.dep_ in set(deps):
                objs.extend(self._expand_conjuncts(child))
        return objs

    # --------------------------------------------------------- sentence logic
    def _extract_sentence(self, sent: Span) -> list[Triple]:
        triples: list[Triple] = []
        text = sent.text.strip()
        for token in sent:
            if token.dep_ in {"attr", "acomp"} and token.head.lemma_ == "be":
                triples.extend(self._copular(token, token.head, text))
        for token in sent:
            if token.pos_ in {"VERB", "AUX"}:
                lemma = token.lemma_
                if lemma in _HAVE_LEMMAS and not self._is_auxiliary(token):
                    triples.extend(self._possessive(token, text))
                elif lemma != "be":
                    triples.extend(self._naming_equivalence(token, text))
                    triples.extend(self._modal_capability(token, text))
                    triples.extend(self._transitive(token, text))
                    triples.extend(self._prepositional(token, text))
        return triples

    # ----------------------------------------------------------- equivalence
    def _naming_equivalence(self, verb: Token, text: str) -> list[Triple]:
        """Passive naming: "X is (also) called / known as Y" -> equivalence."""
        if verb.lemma_ not in {"call", "name", "term", "know", "refer", "define"}:
            return []
        subjects = self._subjects(verb)
        if not subjects:
            return []
        objects = self._objects(verb, {"oprd", "attr"})
        for prep in [c for c in verb.children if c.dep_ == "prep" and c.text in {"as", "to"}]:
            objects.extend(c for c in prep.children if c.dep_ == "pobj")
        return [
            self._mk(s, "equivalent_to", o, RelationType.EQUIVALENCE, 0.85, text)
            for s in subjects for o in objects
        ]

    @staticmethod
    def _is_auxiliary(token: Token) -> bool:
        """True when ``have`` is an auxiliary ("has eaten") not a main verb."""
        return token.dep_ in {"aux", "auxpass"}

    # ------------------------------------------------------------- copular
    def _copular(self, comp: Token, be: Token, text: str) -> list[Triple]:
        subjects = self._subjects(be)
        if not subjects:
            return []

        # Adjectival complement: "The car is red" -> attribute. We key off the
        # dependency label (``acomp``) rather than POS: the small model often
        # mis-tags predicate nouns like "mammal" as ADJ, but their dependency
        # is reliably ``attr``, which we want to treat as taxonomy below.
        if comp.dep_ == "acomp":
            objs = self._expand_conjuncts(comp)
            return [
                self._mk(s, "has_quality", o, RelationType.ATTRIBUTE, 0.8, text,
                         literal=True)
                for s in subjects for o in objs
            ]

        # Nominal complement. Detect "kind/type of Y" redirection.
        target = comp
        if comp.lemma_ in _KIND_NOUNS:
            of = next((c for c in comp.children if c.dep_ == "prep" and c.text == "of"), None)
            if of is not None:
                pobj = next((c for c in of.children if c.dep_ == "pobj"), None)
                if pobj is not None:
                    target = pobj

        # Equivalence cue: "is also called / also known as / is also a".
        is_equiv = any(
            t.lemma_ in {"also", "aka"} for t in be.subtree
        ) or any(t.lemma_ in {"call", "know"} for t in comp.children)

        triples: list[Triple] = []
        for s in subjects:
            for o in self._expand_conjuncts(target):
                if is_equiv:
                    triples.append(self._mk(s, "equivalent_to", o,
                                            RelationType.EQUIVALENCE, 0.85, text))
                elif self._is_individual(s):
                    triples.append(self._mk(s, "instance_of", o,
                                            RelationType.INSTANTIATION, 0.9, text))
                else:
                    triples.append(self._mk(s, "is_a", o,
                                            RelationType.TAXONOMIC, 0.95, text))
        triples.extend(self._adjective_attrs(subjects, text))
        return triples

    # ----------------------------------------------------------- possessive
    def _possessive(self, verb: Token, text: str) -> list[Triple]:
        subjects = self._subjects(verb)
        objects = self._objects(verb, {"dobj", "dative"})
        triples: list[Triple] = []
        for s in subjects:
            for o in objects:
                if o.lemma_ in _ATTRIBUTE_NOUNS:
                    triples.append(self._mk(s, "has_attribute", o,
                                            RelationType.ATTRIBUTE, 0.8, text,
                                            literal=True))
                else:
                    triples.append(self._mk(s, "has_part", o,
                                            RelationType.PART_WHOLE, 0.85, text))
        return triples

    # ----------------------------------------------------------- capability
    def _modal_capability(self, verb: Token, text: str) -> list[Triple]:
        has_modal = any(
            c.dep_ == "aux" and c.lemma_ in {"can", "could"} for c in verb.children
        )
        if not has_modal:
            return []
        subjects = self._subjects(verb)
        dobjs = self._objects(verb, {"dobj"})
        triples: list[Triple] = []
        pred = f"can_{verb.lemma_}"
        if dobjs:
            for s in subjects:
                for o in dobjs:
                    triples.append(self._mk(s, pred, o, RelationType.CAPABILITY,
                                            0.85, text))
        else:
            for s in subjects:
                sname, slabel = self._concept(s)
                triples.append(Triple(sname, "can", normalize_term(verb.lemma_),
                                      RelationType.CAPABILITY, 0.85, text,
                                      slabel, verb.lemma_))
        return triples

    # ----------------------------------------------------------- transitive
    def _transitive(self, verb: Token, text: str) -> list[Triple]:
        if any(c.dep_ == "aux" and c.lemma_ in {"can", "could"} for c in verb.children):
            return []  # handled as capability
        subjects = self._subjects(verb)
        objects = self._objects(verb, {"dobj"})
        if not subjects or not objects:
            return []
        pred = normalize_term(verb.lemma_)
        return [
            self._mk(s, pred, o, RelationType.OBJECT_PROPERTY, 0.8, text)
            for s in subjects for o in objects
        ]

    # --------------------------------------------------------- prepositional
    def _prepositional(self, verb: Token, text: str) -> list[Triple]:
        # Only fire when there is no direct object, to avoid noisy adjuncts
        # like "chases a cat in the park". Passive verbs (made/located/used)
        # have no dobj and so are covered here.
        if any(c.dep_ == "dobj" for c in verb.children):
            return []
        subjects = self._subjects(verb)
        if not subjects:
            return []
        triples: list[Triple] = []
        for prep in [c for c in verb.children
                     if c.dep_ in {"prep", "agent"} and c.text.lower() != "as"]:
            pobjs = [c for c in prep.children if c.dep_ == "pobj"]
            for prep_obj in pobjs:
                for o in self._expand_conjuncts(prep_obj):
                    rel, pred = self._classify_prep(verb, prep)
                    for s in subjects:
                        triples.append(self._mk(s, pred, o, rel, 0.75, text))
        return triples

    @staticmethod
    def _classify_prep(verb: Token, prep: Token) -> tuple[RelationType, str]:
        lemma, p = verb.lemma_, prep.text.lower()
        if lemma in {"make", "compose", "build", "construct"} and p in {"of", "from"}:
            return RelationType.COMPOSITION, "made_of"
        if lemma == "use" and p in {"for", "to"}:
            return RelationType.PURPOSE, "used_for"
        if lemma in {"locate", "situate", "find", "place"} and p in _SPATIAL_PREPS:
            return RelationType.SPATIAL, "located_in"
        if p in _SPATIAL_PREPS:
            return RelationType.SPATIAL, normalize_term(f"{lemma}_{p}")
        return RelationType.OBJECT_PROPERTY, normalize_term(f"{lemma}_{p}")

    # ----------------------------------------------------------- attributes
    def _adjective_attrs(self, heads: list[Token], text: str) -> list[Triple]:
        """Adjectival modifiers on subjects: "a fast car" -> car has_quality fast."""
        out: list[Triple] = []
        for head in heads:
            for child in head.children:
                if child.dep_ == "amod":
                    out.append(self._mk(head, "has_quality", child,
                                        RelationType.ATTRIBUTE, 0.7, text,
                                        literal=True))
        return out

    # --------------------------------------------------------------- builder
    def _mk(self, subj: Token, pred: str, obj: Token, rel: RelationType,
            conf: float, text: str, literal: bool = False) -> Triple:
        sname, slabel = self._concept(subj)
        if literal:
            oname, olabel = normalize_term(obj.lemma_), obj.lemma_
        else:
            oname, olabel = self._concept(obj)
        return Triple(sname, pred, oname, rel, conf, text, slabel, olabel)


def _dedupe(triples: list[Triple]) -> list[Triple]:
    """Keep the highest-confidence triple per ``(s, p, o)`` key."""
    best: dict[tuple[str, str, str], Triple] = {}
    for t in triples:
        if not t.subject or not t.object:
            continue
        existing = best.get(t.key())
        if existing is None or t.confidence > existing.confidence:
            best[t.key()] = t
    return list(best.values())

# Changelog

## v2 — correctness, fidelity, reasoning, and an LLM backend

Iteration on v1's limitations, found by stress-testing the extractor against
hard linguistic constructions and fixing the failure modes.

### Tier 1 — correctness (eliminated false-fact bugs)
- **Negation** (*not* / *cannot* / *no X*) now emits `owl:disjointWith` for
  copular sentences and asserts nothing otherwise — previously it asserted the
  *opposite* of the stated fact.
- **`or` disjunction** is modelled as `rdfs:subClassOf owl:unionOf` instead of
  being (incorrectly) treated as conjunction.
- **Coreference**: a pronoun subject (*“It has a tail.”*) resolves to the
  previous sentence's subject; unresolvable pronouns drop rather than produce
  `(it, …)` triples.
- **Coordinated verbs** share a subject (*“makes honey and collects nectar”*).
- Adverbial-clause noise (*“Because it rains …”*) no longer yields junk triples.

### Tier 2 — fidelity
- **Cardinality**: *“four wheels”* → an `owl:qualifiedCardinality` restriction.
- **Object-side adjectives**: *“a large carnivore”* → `has_quality large`.
- **Appositives**: *“Rex, a poodle, is a dog”* → `rex instance_of poodle`.
- **“are the same”** → `owl:equivalentClass` between coordinated subjects.

### New capabilities
- **LLM extraction backend** (`Pipeline(backend="llm")`): Claude with structured
  outputs, same `Triple` schema and OWL builder; benchmarked against the rules
  via `eval/benchmark.py`.
- **OWL-RL reasoning** (`onto.reasoner.materialize()`) and **consistency
  checking** (`check_consistency()`) that detects disjointness violations.
- **Interactive HTML visualization** (`onto.visualize(path)`), self-contained.
- New CLI commands `reason` and `visualize`; new `POST /reason` API endpoint.

### Evaluation
- Precision **91.7% → 97.6%**, Recall **94.3% → 95.2%**, F1 **93.0% → 96.4%**,
  on an expanded, deliberately harder corpus (18 distinct relation types).
- Test suite grown from 38 to 48 tests.

## v1 — initial release
- Rule-based CNL → OWL/RDF extraction across 15+ relation types, query engine,
  FastAPI service, CLI, evaluation harness, CI, Docker.

# CNL Ontology Generator

[![CI](https://github.com/27-ganesh-07/cnl-ontology-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/27-ganesh-07/cnl-ontology-generator/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Automatically construct **OWL/RDF ontologies and knowledge graphs from controlled
natural language (CNL)**. Point it at a set of declarative sentences and it returns
a queryable, formally-typed ontology — classes, individuals, taxonomies, and 15+
kinds of semantic relations — that you can **reason over, check for consistency,
and visualize**, exposed through a Python API, a CLI, and a REST service.

Two interchangeable extraction backends behind one interface:

- **`rules`** (default) — a high-precision spaCy dependency-pattern extractor.
- **`llm`** — a Claude-backed extractor with structured outputs, for free-form
  prose. Both are benchmarked head-to-head on the same gold set.

> This is a clean, open-source reimplementation of the core idea from my
> M.Tech. thesis at IIT Madras (*“Ontology Generation from Controlled Natural
> Language”*, Guide: Prof. Sreenivasa Kumar P). It rebuilds the NLP-to-ontology
> pipeline with modern tooling (spaCy 3, rdflib 7, FastAPI) and an honest,
> reproducible evaluation harness.

---

## What it does

Given input like:

```
A poodle is a dog. A dog is a mammal. A mammal is an animal.
Rex is a poodle. A dog has a tail. A dog can bark.
A car is also called an automobile. A wheel is made of rubber.
```

it produces a formal ontology you can reason over:

```turtle
onto:poodle  a owl:Class ;  rdfs:subClassOf onto:dog .
onto:dog     a owl:Class ;  rdfs:subClassOf onto:mammal ;
             onto:has_part onto:tail ;  onto:can onto:bark .
onto:rex     a owl:NamedIndividual, onto:poodle .
onto:car     owl:equivalentClass onto:automobile .
onto:wheel   onto:made_of onto:rubber .
```

and answer questions about it:

```python
onto.query.superclasses("poodle")   # ['dog', 'mammal', 'animal']  (transitive)
onto.query.instances("poodle")       # ['rex']
onto.query.relations("dog")          # has_part:tail, can:bark, ...
```

## Architecture

```mermaid
flowchart LR
    A[CNL text] --> B[spaCy<br/>dependency parse]
    B --> C[TripleExtractor<br/>pattern matching]
    C --> D[Triples<br/>s, p, o, type, confidence]
    D --> E[OntologyBuilder<br/>rdflib → OWL/RDFS]
    E --> F[(RDF graph)]
    F --> G[QueryEngine<br/>SPARQL + helpers]
    F --> H[Serialise<br/>Turtle / RDF-XML / JSON-LD]
    G --> I[REST API / CLI]
    H --> I
```

The pipeline is deliberately staged so each layer is independently testable:

| Module | Responsibility |
|--------|----------------|
| `cnlonto.nlp` | Cached spaCy pipeline |
| `cnlonto.extractor` | Dependency-pattern → `Triple` extraction |
| `cnlonto.ontology` | `Triple` → OWL/RDFS graph (rdflib) |
| `cnlonto.query` | SPARQL + convenience queries (transitive closures) |
| `cnlonto.pipeline` | End-to-end façade returning an `Ontology` |
| `cnlonto.api` / `cnlonto.cli` | REST and command-line interfaces |

## Supported relation types

The extractor recognises a broad family of constructions and maps each to the
faithful OWL construct:

| Construction (example) | Relation | OWL rendering |
|------------------------|----------|---------------|
| *A dog is an animal* | taxonomic (`is_a`) | `rdfs:subClassOf` |
| *Rex is a dog* | instantiation (`instance_of`) | `rdf:type` |
| *A car is also called an automobile* | equivalence | `owl:equivalentClass` |
| *A car has an engine* | part–whole (`has_part`) | `owl:ObjectProperty` |
| *A car has a colour* / *the car is red* | attribute | `owl:DatatypeProperty` |
| *A bird can fly* | capability (`can_*`) | `owl:ObjectProperty` |
| *A dog chases a cat* | object property (verb) | `owl:ObjectProperty` |
| *A cat lives in a house* | spatial (`located_in`, …) | `owl:ObjectProperty` |
| *A wheel is made of rubber* | composition (`made_of`) | `owl:ObjectProperty` |
| *A knife is used for cutting* | purpose (`used_for`) | `owl:ObjectProperty` |
| *A whale is **not** a fish* | disjointness | `owl:disjointWith` |
| *A pet is a dog **or** a cat* | union | `rdfs:subClassOf owl:unionOf` |

Plus handling for **negation** (*not* / *cannot* / *no X* — asserts disjointness
or nothing, never the false positive), **coreference** (*A dog is an animal. **It**
has a tail.* → `dog has_part tail`), **coordination** (`and` → multiple triples,
`or` → a union class), **cardinality** (*four wheels* → an `owl:qualifiedCardinality`
restriction), **object-side adjectives** (*a large carnivore* → `has_quality large`),
**appositives** (*Rex, a poodle, is a dog*), **compound nouns** (*sports car* →
`sports_car`), **“kind of” redirection**, and **relative clauses** (resolving the
relative pronoun to its antecedent).

## Quickstart

```bash
git clone https://github.com/27-ganesh-07/cnl-ontology-generator.git
cd cnl-ontology-generator

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python examples/demo.py          # end-to-end demonstration
```

## Usage

### Python

```python
from cnlonto import Pipeline

onto = Pipeline().run("A poodle is a dog. A dog is an animal. Rex is a poodle.")
print(onto.stats)                       # {'classes': 3, 'individuals': 1, ...}
print(onto.query.superclasses("poodle"))  # ['animal', 'dog']
print(onto.serialize("turtle"))
```

### Reasoning, consistency & visualization

```python
onto = Pipeline().run("A shark is a fish. A shark is a mammal. A fish is not a mammal.")

r = onto.reasoner
r.inferred_count()        # OWL-RL entailments materialised (e.g. transitive subClassOf)
r.is_consistent           # False — shark can't be in two disjoint classes
r.check_consistency()     # [class 'shark' is in both disjoint classes 'fish' and 'mammal']

onto.visualize("graph.html")   # standalone interactive knowledge-graph (no CDN)
```

### LLM backend (Claude)

```python
# Same interface, Claude-backed extraction with structured outputs.
# Requires: pip install anthropic  +  ANTHROPIC_API_KEY
onto = Pipeline(backend="llm").run("Cheetahs, which are big cats, outrun most prey.")
```

### CLI

```bash
# Build an ontology from a file and write Turtle
cnlonto build data/sample_corpus.txt --out animals.ttl

# Extract raw triples as JSON
cnlonto extract "A dog is an animal. A dog has a tail."

# Query the ontology derived from a corpus
cnlonto query data/sample_corpus.txt --kind superclasses --term poodle

# Materialise inferences and check consistency
cnlonto reason "A shark is a fish. A shark is a mammal. A fish is not a mammal."

# Write an interactive HTML knowledge graph
cnlonto visualize data/sample_corpus.txt --out animals.html

# Serve the REST API
cnlonto serve --port 8000
```

### REST API

```bash
cnlonto serve              # or: uvicorn cnlonto.api:app --reload
```

Then open `http://127.0.0.1:8000/docs` for interactive Swagger docs, or:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"text":"A poodle is a dog. A dog is an animal.","kind":"superclasses","term":"poodle"}'
# {"kind":"superclasses","term":"poodle","result":["animal","dog"]}
```

| Endpoint | Purpose |
|----------|---------|
| `POST /extract` | text → triples + stats |
| `POST /ontology` | text → serialised ontology (`turtle` / `xml` / `json-ld`) |
| `POST /query` | superclasses / subclasses / instances / relations / terms |
| `POST /sparql` | run an arbitrary SPARQL query against the generated graph |
| `POST /reason` | materialise inferences + report disjointness consistency |
| `GET /health` | liveness probe |

## Evaluation

Quality is measured against a **human-annotated gold set**
(`data/gold/gold_triples.json`) over a deliberately challenging corpus that
includes coordination, relative clauses, named entities, and **negation**
(which the rule-based extractor does not model — included on purpose to surface
its real failure mode).

```bash
python eval/evaluate.py
```

| Metric | v1 | v2 |
|--------|----|----|
| Precision | 91.7% | **97.6%** (40/41) |
| Recall | 94.3% | **95.2%** (40/42) |
| F1 | 93.0% | **96.4%** |
| Distinct relation types | 16 | **18** |

**v2 closed the v1 error modes.** The three v1 false positives were negated
sentences asserted as positive facts; v2 emits `owl:disjointWith` instead. The v1
false negatives (object-side adjectives) are now captured. The remaining gaps are
deliberately kept in the corpus to keep the metric honest:

- *False positive* — `cheetah has_quality fast` from *“faster than a lion”*
  (comparatives are not modelled).
- *False negatives* — `cheetah faster_than lion` and `library lend_to member`
  (comparatives and ditransitive recipients).

The evaluation doubles as a **CI regression gate** (fails below 80% precision).

### Rules vs LLM benchmark

`python eval/benchmark.py` scores both backends on the same gold set (the LLM
backend is skipped, not failed, when `ANTHROPIC_API_KEY` is unset):

```
backend      precision    recall        f1
rules            97.6%     95.2%     96.4%
llm                 …         …         …    (requires ANTHROPIC_API_KEY)
```

## Project structure

```
src/cnlonto/      core library:
                    nlp, extractor (rules), llm_extractor (Claude), ontology,
                    query, reasoning, viz, pipeline, api, cli
tests/            pytest suite (48 tests) across every module
eval/             evaluate.py (precision/recall gate) + benchmark.py (rules vs LLM)
data/             sample + evaluation corpora and the gold annotations
examples/         runnable demo
.github/          CI workflow
Dockerfile        containerised REST service
```

## Design notes

- **Precision over recall.** Each pattern is conservative and carries a
  calibrated confidence — the right trade-off for *controlled* language, where
  sentences are well-formed and a wrong axiom pollutes downstream reasoning.
- **Faithful OWL semantics.** Taxonomy, instantiation, equivalence, datatype vs
  object properties are distinguished rather than dumped into generic triples,
  so the output is usable by standard OWL reasoners and SPARQL engines.
- **Robust to small-model noise.** Branching on dependency labels rather than
  POS tags recovers correct taxonomy even when `en_core_web_sm` mis-tags a
  predicate noun as an adjective (see `test_predicate_noun_mistagged…`).

## Limitations & future work

**Addressed in v2:** negation & quantifiers (now `owl:disjointWith`), `or`
disjunction (`owl:unionOf`), sentence-level coreference, cardinality restrictions,
object-side adjectives, appositives, OWL-RL reasoning + consistency checking, an
LLM extraction backend, and an interactive graph visualization.

**Remaining:**

- **Comparatives** (*“faster than a lion”*) are flattened to a quality rather
  than a `faster_than` relation — the main residual false positive.
- **Ditransitive recipients** (*“lends books to members”*) drop the recipient.
- Coreference is sentence-adjacent only (last-subject heuristic, no full
  coref model).
- The `llm` backend depends on an external API; the `rules` backend stays
  fully local and deterministic.

## License

MIT — see [LICENSE](LICENSE).

# CNL Ontology Generator

[![CI](https://github.com/27-ganesh-07/cnl-ontology-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/27-ganesh-07/cnl-ontology-generator/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Automatically construct **OWL/RDF ontologies and knowledge graphs from controlled
natural language (CNL)** using syntactic dependency parsing. Point it at a set of
declarative sentences and it returns a queryable, formally-typed ontology — classes,
individuals, taxonomies, and 15+ kinds of semantic relations — exposed through a
Python API, a CLI, and a REST service.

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

Plus handling for **coordination** (*Dogs and cats are pets* → two triples),
**compound nouns** (*sports car* → `sports_car`), **“kind of” redirection**
(*a dog is a kind of animal* → `dog ⊑ animal`), and **relative clauses**
(*an animal that lays eggs* resolves the relative pronoun to its antecedent).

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

### CLI

```bash
# Build an ontology from a file and write Turtle
cnlonto build data/sample_corpus.txt --out animals.ttl

# Extract raw triples as JSON
cnlonto extract "A dog is an animal. A dog has a tail."

# Query the ontology derived from a corpus
cnlonto query data/sample_corpus.txt --kind superclasses --term poodle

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

| Metric | Score |
|--------|-------|
| Precision | **91.7%** (33/36) |
| Recall | **94.3%** (33/35) |
| F1 | **93.0%** |
| Distinct relation types | **16** |

**Error analysis** (printed by the harness):

- *False positives* — all three are negated sentences (*“A whale is **not** a
  fish”*) asserted as positive facts. Negation handling is the single biggest
  precision lever.
- *False negatives* — object-side adjectival attributes (*“a **large**
  carnivore”* → `lion has_quality large`), which the current rules attach only
  to subjects.

The evaluation doubles as a **CI regression gate**: the build fails if precision
drops below 80%.

## Project structure

```
src/cnlonto/      core library (nlp, extractor, ontology, query, pipeline, api, cli)
tests/            pytest suite (extractor, ontology, query/pipeline, API)
eval/             precision/recall harness against the gold set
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

- **No negation / quantifier handling** — the largest source of false positives.
- Rule-based extraction trades coverage of free-form prose for high precision on
  CNL; a hybrid with a fine-tuned transformer (or an LLM extractor with the same
  OWL schema as a constrained output) would extend it to open-domain text.
- Coreference across sentences is not resolved.
- Cardinality (*“four wheels”*) is detected but not yet emitted as OWL
  cardinality restrictions.

## License

MIT — see [LICENSE](LICENSE).

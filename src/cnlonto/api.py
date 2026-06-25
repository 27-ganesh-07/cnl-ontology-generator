"""FastAPI service exposing the ontology pipeline.

Endpoints
---------
* ``POST /extract``   - text -> triples + ontology stats
* ``POST /ontology``  - text -> serialised ontology (turtle/xml/json-ld)
* ``POST /query``     - text + a query -> answers (superclasses, instances, ...)
* ``POST /sparql``    - text + raw SPARQL -> result rows
* ``GET  /health``    - liveness probe

The spaCy model is loaded once at startup (it is cached in :mod:`cnlonto.nlp`),
so request latency is dominated by parsing, not model loading.
"""

from __future__ import annotations

from enum import Enum

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import Pipeline

app = FastAPI(
    title="CNL Ontology Generator",
    version=__version__,
    description="Construct OWL/RDF ontologies from controlled natural language.",
)

# Single shared pipeline (and therefore a single cached spaCy model).
_pipeline = Pipeline()


# ------------------------------------------------------------------- schemas
class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, examples=["A dog is an animal. A dog has a tail."])


class SerializeFormat(str, Enum):
    turtle = "turtle"
    xml = "xml"
    json_ld = "json-ld"


class OntologyRequest(ExtractRequest):
    format: SerializeFormat = SerializeFormat.turtle


class QueryKind(str, Enum):
    superclasses = "superclasses"
    subclasses = "subclasses"
    instances = "instances"
    relations = "relations"
    terms = "terms"


class QueryRequest(ExtractRequest):
    kind: QueryKind
    term: str | None = Field(None, description="Required for all kinds except 'terms'.")
    transitive: bool = True


class SparqlRequest(ExtractRequest):
    query: str


# -------------------------------------------------------------------- routes
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/extract")
def extract(req: ExtractRequest) -> dict:
    return _pipeline.run(req.text).to_dict()


@app.post("/ontology")
def ontology(req: OntologyRequest) -> dict:
    onto = _pipeline.run(req.text)
    return {
        "format": req.format.value,
        "stats": onto.stats,
        "ontology": onto.serialize(req.format.value),
    }


@app.post("/query")
def query(req: QueryRequest) -> dict:
    q = _pipeline.run(req.text).query
    if req.kind is QueryKind.terms:
        return {"kind": req.kind.value, "result": q.terms()}
    if not req.term:
        raise HTTPException(422, f"'term' is required for kind='{req.kind.value}'")
    dispatch = {
        QueryKind.superclasses: lambda: q.superclasses(req.term, transitive=req.transitive),
        QueryKind.subclasses: lambda: q.subclasses(req.term, transitive=req.transitive),
        QueryKind.instances: lambda: q.instances(req.term),
        QueryKind.relations: lambda: q.relations(req.term),
    }
    return {"kind": req.kind.value, "term": req.term, "result": dispatch[req.kind]()}


@app.post("/reason")
def reason(req: ExtractRequest) -> dict:
    """Materialise OWL-RL inferences and report disjointness consistency."""
    reasoner = _pipeline.run(req.text).reasoner
    violations = reasoner.check_consistency()
    return {
        "consistent": not violations,
        "inferred_triples": reasoner.inferred_count(),
        "violations": [
            {"kind": v.kind, "term": v.term, "disjoint_with": [v.disjoint_a, v.disjoint_b]}
            for v in violations
        ],
    }


@app.post("/sparql")
def sparql(req: SparqlRequest) -> dict:
    q = _pipeline.run(req.text).query
    try:
        rows = q.sparql(req.query)
    except Exception as exc:  # noqa: BLE001 - surface SPARQL errors to caller
        raise HTTPException(400, f"Invalid SPARQL query: {exc}") from exc
    return {"count": len(rows), "rows": rows}

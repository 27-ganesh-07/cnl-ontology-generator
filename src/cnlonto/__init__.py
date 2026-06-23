"""CNL Ontology Generator.

Automatically construct OWL/RDF ontologies and knowledge graphs from
controlled natural language using syntactic dependency parsing.

Typical usage::

    from cnlonto import Pipeline

    onto = Pipeline().run("A dog is an animal. A dog has a tail.")
    print(onto.stats)
    print(onto.query.superclasses("dog"))
    print(onto.serialize("turtle"))
"""

from .extractor import TripleExtractor
from .models import RelationType, Triple
from .ontology import OntologyBuilder
from .pipeline import Ontology, Pipeline
from .query import QueryEngine

__version__ = "0.1.0"

__all__ = [
    "Pipeline",
    "Ontology",
    "TripleExtractor",
    "OntologyBuilder",
    "QueryEngine",
    "Triple",
    "RelationType",
    "__version__",
]

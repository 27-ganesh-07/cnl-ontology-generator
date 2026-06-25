"""Command line interface for the CNL Ontology Generator.

Examples::

    # Build an ontology from a file and print Turtle
    cnlonto build data/sample_corpus.txt --format turtle

    # Extract raw triples as JSON
    cnlonto extract "A dog is an animal. A dog has a tail."

    # Query the ontology derived from a file
    cnlonto query data/sample_corpus.txt --kind superclasses --term poodle

    # Serve the REST API
    cnlonto serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import Pipeline


def _read_text(source: str) -> str:
    """Treat ``source`` as a file path if it exists, else as literal text."""
    path = Path(source)
    if path.exists():
        return path.read_text(encoding="utf-8")
    return source


def _cmd_extract(args: argparse.Namespace) -> int:
    onto = Pipeline().run(_read_text(args.source))
    print(json.dumps(onto.to_dict(), indent=2))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    onto = Pipeline().run(_read_text(args.source))
    output = onto.serialize(args.format)
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"Wrote {args.format} ontology to {args.out}", file=sys.stderr)
        print(json.dumps(onto.stats, indent=2), file=sys.stderr)
    else:
        print(output)
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    q = Pipeline().run(_read_text(args.source)).query
    if args.kind == "terms":
        result = q.terms()
    elif not args.term:
        print(f"error: --term is required for kind '{args.kind}'", file=sys.stderr)
        return 2
    elif args.kind == "superclasses":
        result = q.superclasses(args.term, transitive=not args.direct)
    elif args.kind == "subclasses":
        result = q.subclasses(args.term, transitive=not args.direct)
    elif args.kind == "instances":
        result = q.instances(args.term)
    else:  # relations
        result = q.relations(args.term)
    print(json.dumps(result, indent=2))
    return 0


def _cmd_reason(args: argparse.Namespace) -> int:
    onto = Pipeline().run(_read_text(args.source))
    reasoner = onto.reasoner
    violations = reasoner.check_consistency()
    result = {
        "consistent": not violations,
        "inferred_triples": reasoner.inferred_count(),
        "violations": [
            {"kind": v.kind, "term": v.term,
             "disjoint_with": [v.disjoint_a, v.disjoint_b]}
            for v in violations
        ],
    }
    print(json.dumps(result, indent=2))
    return 0 if not violations else 1


def _cmd_visualize(args: argparse.Namespace) -> int:
    onto = Pipeline().run(_read_text(args.source))
    out = onto.visualize(args.out)
    print(f"Wrote interactive graph to {out}", file=sys.stderr)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("cnlonto.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cnlonto",
        description="Generate OWL/RDF ontologies from controlled natural language.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Extract triples as JSON")
    p_extract.add_argument("source", help="Text, or a path to a .txt file")
    p_extract.set_defaults(func=_cmd_extract)

    p_build = sub.add_parser("build", help="Build and serialise an ontology")
    p_build.add_argument("source", help="Text, or a path to a .txt file")
    p_build.add_argument("--format", choices=["turtle", "xml", "json-ld"],
                         default="turtle")
    p_build.add_argument("--out", help="Write to this file instead of stdout")
    p_build.set_defaults(func=_cmd_build)

    p_query = sub.add_parser("query", help="Query a generated ontology")
    p_query.add_argument("source", help="Text, or a path to a .txt file")
    p_query.add_argument("--kind", required=True,
                         choices=["superclasses", "subclasses", "instances",
                                  "relations", "terms"])
    p_query.add_argument("--term", help="Term to query (not needed for 'terms')")
    p_query.add_argument("--direct", action="store_true",
                         help="Only direct relations (no transitive closure)")
    p_query.set_defaults(func=_cmd_query)

    p_reason = sub.add_parser("reason", help="Materialise inferences + check consistency")
    p_reason.add_argument("source", help="Text, or a path to a .txt file")
    p_reason.set_defaults(func=_cmd_reason)

    p_viz = sub.add_parser("visualize", help="Write an interactive HTML graph")
    p_viz.add_argument("source", help="Text, or a path to a .txt file")
    p_viz.add_argument("--out", default="ontology.html", help="Output HTML path")
    p_viz.set_defaults(func=_cmd_visualize)

    p_serve = sub.add_parser("serve", help="Run the REST API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

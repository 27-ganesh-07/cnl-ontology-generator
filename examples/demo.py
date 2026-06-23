"""Minimal end-to-end demonstration of the CNL Ontology Generator.

Run with::

    python examples/demo.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cnlonto import Pipeline  # noqa: E402

TEXT = """
A poodle is a dog. A dog is a mammal. A mammal is an animal.
Rex is a poodle. A dog has a tail. A dog can bark. A dog chases a cat.
A car is a vehicle. A car has an engine. A wheel is made of rubber.
A car is also called an automobile.
"""


def main() -> None:
    onto = Pipeline().run(TEXT)

    print("Extracted triples:")
    for t in onto.triples:
        print(f"  ({t.subject} -[{t.predicate}]-> {t.object})  "
              f"[{t.relation_type.value}, conf={t.confidence:.2f}]")

    print("\nOntology statistics:", onto.stats)

    q = onto.query
    print("\nTransitive superclasses of 'poodle':", q.superclasses("poodle"))
    print("Subclasses of 'animal':", q.subclasses("animal"))
    print("Instances of 'poodle':", q.instances("poodle"))
    print("Relations of 'dog':", q.relations("dog"))

    print("\n--- Generated ontology (Turtle) ---")
    print(onto.serialize("turtle"))


if __name__ == "__main__":
    main()

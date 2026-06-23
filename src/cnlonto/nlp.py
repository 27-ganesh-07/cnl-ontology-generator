"""Thin wrapper around spaCy.

Loading a spaCy model is expensive (~0.5s), so we cache it per model name and
reuse the pipeline across requests. The rest of the codebase only ever talks to
spaCy through :func:`get_nlp`, which keeps the dependency localised and makes it
trivial to swap models in tests.
"""

from __future__ import annotations

import functools

import spacy
from spacy.language import Language

DEFAULT_MODEL = "en_core_web_sm"


@functools.lru_cache(maxsize=4)
def get_nlp(model: str = DEFAULT_MODEL) -> Language:
    """Return a cached spaCy pipeline for ``model``.

    Raises a friendly error if the model is not installed, pointing the user at
    the download command instead of spaCy's terse ``OSError``.
    """

    try:
        return spacy.load(model)
    except OSError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"spaCy model '{model}' is not installed. Install it with:\n"
            f"    python -m spacy download {model}"
        ) from exc

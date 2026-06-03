"""ragguard_verify — Citation Verification Engine.

Detects hallucinated references in RAG-generated text by:

1. Extracting citations with :class:`~ragguard_verify.extractor.CitationExtractor`
2. Verifying against a local corpus with :class:`~ragguard_verify.corpus.CorpusVerifier`
3. Optionally fetching live web evidence with :class:`~ragguard_verify.web.WebVerifier`
4. Assigning VERIFIED / HALLUCINATED / UNVERIFIED / PARTIAL labels
   via :class:`~ragguard_verify.flagger.HallucinationFlagger`

Labels::

    VERIFIED      — citation confirmed in corpus or web
    HALLUCINATED  — citation definitively not found (high-confidence)
    UNVERIFIED    — could not be confirmed (budget exhausted, timeout, etc.)
    PARTIAL       — partially matched (title similar but details differ)

Public surface::

    from ragguard_verify import (
        CitationExtractor, CorpusVerifier, WebVerifier,
        HallucinationFlagger, VerifyLabel, Citation, VerifyResult
    )
"""

from ragguard_verify.corpus import CorpusVerifier
from ragguard_verify.extractor import Citation, CitationExtractor, CitationStyle
from ragguard_verify.flagger import HallucinationFlagger, VerifyLabel, VerifyResult
from ragguard_verify.web import WebVerifier

__all__: list[str] = [
    "Citation",
    "CitationExtractor",
    "CitationStyle",
    "CorpusVerifier",
    "HallucinationFlagger",
    "VerifyLabel",
    "VerifyResult",
    "WebVerifier",
]
__version__: str = "0.1.0"

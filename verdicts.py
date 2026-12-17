"""Normalise free-text fact-check verdicts into a few classes.

IMPORTANT: a fact-check verdict describes a *claim*, not the article it was
matched to. Treat the result as a hint for human review, never as ground truth.
"""
import re

_NEGATED_TRUE = re.compile(r"\b(not|isn'?t|never|un)\s*(true|correct|accurate)\b|\buntrue\b")
_SATIRE = re.compile(r"\b(satire|satirical|sarcas\w*|parody|joke)\b")
_MIXED = re.compile(
    r"\b(mislead\w*|mixture|mixed|partly|partially|half|needs? context|out of context|"
    r"not the whole story|contexto|altered|unproven|unverified|exaggerat\w*|outdated|old)\b")
_FAKE = re.compile(
    r"\b(false|fake|hoax|fabricated|fabricat\w*|incorrect|inaccurate|bogus|debunked|"
    r"no evidence|unsupported|pants on fire|falso|falsa|errado|enganoso|keliru|salah|palsu|\u0444\u0435\u0439\u043a|\u043b\u043e\u0436\u044c)\b")
_REAL = re.compile(r"\b(true|correct|accurate|verdadeiro|verdadero|confirmed)\b")


def normalize_verdict(verdict):
    """Return one of: fake, real, mixed, satire, unclear, none."""
    if verdict is None or (isinstance(verdict, float) and verdict != verdict):
        return "none"
    v = str(verdict).strip().lower()
    if not v:
        return "none"
    if _SATIRE.search(v):
        return "satire"
    if _NEGATED_TRUE.search(v):
        return "fake"
    # "partly false" must be caught as mixed before the generic "false".
    if _MIXED.search(v) and not re.match(r"^(false|fake)\b", v):
        return "mixed"
    if _FAKE.search(v):
        return "fake"
    if _REAL.search(v):
        return "real"
    return "unclear"

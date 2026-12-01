"""Answer extraction and grading for MATH-style \\boxed{} answers.

Correctness is decided by Hugging Face `math-verify` (symbolic + numeric equivalence),
with a normalised string comparison as a fast path and as a fallback if math-verify
fails on an input. The same equivalence test is used to cluster sampled answers
for majority voting.
"""

from __future__ import annotations

import re
from functools import lru_cache

try:
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify
except ImportError:  # pragma: no cover - grading still works with string matching only
    _mv_parse = _mv_verify = None


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} or \\fbox{...} in text (balanced braces), else None."""
    if not text:
        return None
    best = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*", text):
        start = m.end()
        if start < len(text) and text[start] == "{":
            depth, i = 0, start
            while i < len(text):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        best = text[start + 1 : i]
                        break
                i += 1
        elif m.group(0).startswith("\\boxed "):
            # "\boxed 5" form: token up to whitespace or "$"
            tok = re.match(r"[^\s$]+", text[start:])
            if tok:
                best = tok.group(0)
    return best.strip() if best is not None else None


def extract_answer(text: str) -> str | None:
    return last_boxed(text)


# --------------------------------------------------------------------------- #
# Normalisation (adapted from the Hendrycks MATH / PRM800K graders)
# --------------------------------------------------------------------------- #
_UNIT_WORDS = (
    "degrees?", "cm", "centimeters?", "meters?", "inches?", "inch", "feet", "foot", "ft",
    "units?", "square", "sq", "mph", "hours?", "minutes?", "seconds?", "dollars?", "cents?",
)


def _fix_fracs(s: str) -> str:
    # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}
    s = re.sub(r"\\[dt]?frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\[dt]?frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    return s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def normalize(ans: str | None) -> str:
    """Canonical string for exact matching and for clustering answers."""
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{\s*([^{}]*)\}", r"\1", s)
    # leading "x =" / "k=" etc. for single-variable answers
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    # trailing units
    s = re.sub(r"\s*(?:\\?(?:" + "|".join(_UNIT_WORDS) + r"))(?:\^\{?\d\}?)?\s*$", "", s)
    s = _fix_fracs(s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = s.replace(" ", "")
    # 0.5 -> .5 style canonicalisation is done by math-verify; here strip "1,000" separators
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    s = s.rstrip(".")
    return s


# --------------------------------------------------------------------------- #
# Equivalence
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=200_000)
def _mv_parsed(ans: str):
    return _mv_parse("\\boxed{" + ans + "}", parsing_timeout=5)


@lru_cache(maxsize=500_000)
def is_equiv(pred: str | None, gold: str | None) -> bool:
    """True if pred and gold denote the same answer."""
    if pred is None or gold is None:
        return False
    if normalize(pred) == normalize(gold):
        return True
    if _mv_verify is None:
        return False
    try:
        g, p = _mv_parsed(gold), _mv_parsed(pred)
        if not g or not p:
            return False
        return bool(_mv_verify(g, p, timeout_seconds=5))
    except Exception:  # noqa: BLE001 - parser/timeout failures count as "not equal"
        return False


def grade(text: str, gold: str) -> tuple[str | None, bool]:
    """Extract the final answer from a completion and grade it against gold."""
    pred = extract_answer(text)
    return pred, is_equiv(pred, gold)


def cluster_answers(answers: list[str | None]) -> list[int]:
    """Cluster answers by equivalence for majority voting.

    Returns one cluster id per answer (-1 for missing answers). Greedy: each answer
    joins the first earlier cluster whose representative it is equivalent to.
    Exact normalised-string matches are merged first, so math-verify only runs
    once per pair of distinct strings.
    """
    ids: list[int] = []
    reps: list[str] = []           # representative raw answer per cluster
    by_norm: dict[str, int] = {}
    for a in answers:
        if a is None or normalize(a) == "":
            ids.append(-1)
            continue
        key = normalize(a)
        if key in by_norm:
            ids.append(by_norm[key])
            continue
        cid = next((i for i, r in enumerate(reps) if is_equiv(a, r)), None)
        if cid is None:
            cid = len(reps)
            reps.append(a)
        by_norm[key] = cid
        ids.append(cid)
    return ids

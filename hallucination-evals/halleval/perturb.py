"""Rule-based perturbations that turn a faithful response into an unfaithful one.

Each function returns (new_response, [[start, end]]) where the span marks the
inserted, unsupported text, or None when the perturbation does not apply.
Because we know exactly what we changed, these examples come with free
token-level hallucination labels.
"""
import random
import re

NUM_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])\d+(?:\.\d+)?(?![\w])")
ENT_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}\b")
AUX_RE = re.compile(r"\b(is|are|was|were|can|will|does|did|has|have|should|could)\b(?!\s+not\b|n't)")

STOP_ENTS = {"The", "A", "An", "This", "That", "These", "Those", "It", "In", "On", "At", "For",
             "However", "But", "And", "Or", "If", "When", "While", "Yes", "No", "According",
             "Based", "Context", "Question", "Answer", "Summary", "There", "They", "He", "She",
             "We", "You", "I", "As", "To", "Of", "By", "With", "From"}


def _sentence_initial(text: str, pos: int) -> bool:
    j = pos - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    return j < 0 or text[j] in ".!?:\n\"'("


def perturb_number(resp: str, rng: random.Random):
    ms = list(NUM_RE.finditer(resp))
    if not ms:
        return None
    m = rng.choice(ms)
    old = m.group()
    raw = old.replace(",", "")
    try:
        val = float(raw)
    except ValueError:
        return None
    is_int = "." not in raw
    if is_int and 1900 <= val <= 2100:  # looks like a year
        new_val = val + rng.choice([-1, 1]) * rng.randint(1, 6)
    else:
        delta = max(1.0, abs(val) * rng.uniform(0.15, 0.6))
        new_val = val + rng.choice([-1, 1]) * delta
        if new_val < 0:
            new_val = val + delta
    if is_int:
        new = str(int(round(new_val)))
        if "," in old:
            new = f"{int(new):,}"
    else:
        decimals = len(raw.split(".")[1])
        new = f"{new_val:.{decimals}f}"
    if new == old:
        return None
    out = resp[: m.start()] + new + resp[m.end():]
    return out, [[m.start(), m.start() + len(new)]]


def perturb_entity(resp: str, context: str, rng: random.Random):
    """Swap a named entity in the response for a different one from the context."""
    ctx_ents = {e.group() for e in ENT_RE.finditer(context or "")} - STOP_ENTS
    cands = [m for m in ENT_RE.finditer(resp)
             if m.group() in ctx_ents and not _sentence_initial(resp, m.start())]
    if not cands:
        return None
    m = rng.choice(cands)
    n_words = len(m.group().split())
    repl = sorted(e for e in ctx_ents
                  if e != m.group() and e not in resp and len(e.split()) == n_words)
    if not repl:
        return None
    new = rng.choice(repl)
    out = resp[: m.start()] + new + resp[m.end():]
    return out, [[m.start(), m.start() + len(new)]]


def perturb_negation(resp: str, rng: random.Random):
    ms = list(AUX_RE.finditer(resp))
    if not ms:
        return None
    m = rng.choice(ms)
    out = resp[: m.end()] + " not" + resp[m.end():]
    return out, [[m.start(), m.end() + 4]]


def perturb(resp: str, context: str, rng: random.Random):
    """Try the perturbations in random order; return (text, spans, kind) or None."""
    fns = [("number", lambda: perturb_number(resp, rng)),
           ("entity", lambda: perturb_entity(resp, context, rng)),
           ("negation", lambda: perturb_negation(resp, rng))]
    rng.shuffle(fns)
    for kind, fn in fns:
        res = fn()
        if res is not None:
            return res[0], res[1], kind
    return None

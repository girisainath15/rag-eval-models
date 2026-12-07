"""Torch-free helpers shared by training data code and ONNX inference."""
import re

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def premise(query, context):
    """Segment A: the evidence, with the question in front when there is one."""
    q = (query or "").strip()
    return (f"Question: {q}\n" if q else "") + (context or "").strip()


def sentences_with_offsets(text):
    out, start = [], 0
    for m in SENT_SPLIT.finditer(text):
        out.append((start, m.start(), text[start:m.start()]))
        start = m.end()
    out.append((start, len(text), text[start:]))
    return [s for s in out if s[2].strip()]

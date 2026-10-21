"""Validate the disease mention payload handed to the relation-extraction owner."""
from __future__ import annotations

import math


def to_re_input(prediction: dict) -> dict:
    """Retain original text and [start, end) codepoint offsets, with no re-tokenisation."""
    text, sid = prediction.get("text"), prediction.get("sentence_id")
    if not isinstance(text, str) or not isinstance(sid, str) or not sid:
        raise ValueError("RE input requires original text and a sentence_id.")
    entities = prediction.get("entities")
    if not isinstance(entities, list):
        raise ValueError("entities must be a list, including for no-entity sentences.")
    seen, previous_end, copied = set(), 0, []
    for entity in entities:
        start, end = entity.get("start"), entity.get("end")
        score, eid = entity.get("confidence"), entity.get("entity_id")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(text) or start < previous_end):
            raise ValueError("Entity spans must be ordered, nonoverlapping and within the original text.")
        if entity.get("text") != text[start:end] or entity.get("label") != "Disease":
            raise ValueError("Entity text/label does not match the disease NER contract.")
        if not isinstance(eid, str) or not eid or eid in seen:
            raise ValueError("Entity IDs must be unique within a sentence.")
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Entity confidence must be finite and within [0, 1].")
        seen.add(eid)
        previous_end = end
        copied.append({k: entity[k] for k in
                       ("entity_id", "label", "text", "start", "end", "confidence")})
    return {"sentence_id": sid, "text": text, "entities": copied,
            "offset_convention": "zero_based_start_inclusive_end_exclusive_unicode_codepoints"}

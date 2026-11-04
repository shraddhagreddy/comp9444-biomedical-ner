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


def to_re_notebook_input(prediction: dict, chemical_entities: list[dict] | None = None,
                         *, pmid: str | None = None) -> dict:
    """Arguments for the teammate's extract_relations(text, entities, pmid=...).

    Supply actual chemical predictions/annotations for CID inference. Disease NER
    does not invent chemicals or MeSH concept IDs. Without chemicals this is only
    a disease handoff, not an end-to-end relation prediction.
    """
    payload = to_re_input(prediction)
    text = payload["text"]
    document_id = pmid if pmid is not None else payload["sentence_id"]
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("pmid/document ID must be a nonempty string.")
    if chemical_entities is None:
        chemical_entities = []
    if not isinstance(chemical_entities, list):
        raise ValueError("chemical_entities must be a list of supplied chemical spans.")
    entities = [{**{k: v for k, v in entity.items() if k != "label"}, "type": "Disease"}
                for entity in payload["entities"]]
    seen_chemicals = set()
    for entity in chemical_entities:
        if not isinstance(entity, dict):
            raise ValueError("Each chemical entity must be a dictionary.")
        start, end = entity.get("start"), entity.get("end")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(text) or entity.get("text") != text[start:end]):
            raise ValueError("Chemical spans must match slices of the same original text.")
        if entity.get("type", entity.get("label")) != "Chemical":
            raise ValueError("Supplied chemical spans need type/label Chemical.")
        if (start, end) in seen_chemicals:
            raise ValueError("Duplicate chemical entity span.")
        seen_chemicals.add((start, end))
        copied = {"type": "Chemical", "start": start, "end": end, "text": entity["text"]}
        if "ids" in entity:
            ids = entity["ids"]
            if not isinstance(ids, list) or any(not isinstance(i, str) or not i for i in ids):
                raise ValueError("Concept ids must be a list of nonempty strings.")
            copied["ids"] = ids[:]
        if "confidence" in entity:
            score = entity["confidence"]
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Chemical confidence must be finite and within [0, 1].")
            copied["confidence"] = score
        entities.append(copied)
    entities.sort(key=lambda entity: (entity["start"], entity["end"], entity["type"]))
    return {"text": text, "entities": entities, "pmid": document_id}

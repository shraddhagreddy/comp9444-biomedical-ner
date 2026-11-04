"""Evaluate an actually loaded NER checkpoint on local BIO TSV gold annotations."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

if __package__:
    from .audit_repository import spans
    from .checkpoint_utils import CheckpointError, HERE, ROOT, file_sha256
    from .ner_inference import DiseaseNER, LABELS
else:
    from audit_repository import spans
    from checkpoint_utils import CheckpointError, HERE, ROOT, file_sha256
    from ner_inference import DiseaseNER, LABELS


def read_bio(path: Path) -> list[tuple[list[str], list[str]]]:
    rows, tokens, tags = [], [], []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            if tokens:
                rows.append((tokens, tags))
                tokens, tags = [], []
            continue
        columns = line.split("\t")
        if len(columns) != 2 or not columns[0] or columns[1] not in LABELS:
            raise ValueError(f"Invalid token/BIO row at {path.name}:{line_number}")
        tokens.append(columns[0])
        tags.append(columns[1])
    if tokens:
        rows.append((tokens, tags))
    if not rows:
        raise ValueError("No BIO sentences found.")
    return rows


def evaluate(ner: DiseaseNER, data: Path, *, compare_predictions: Path | None = None) -> dict:
    begin = time.perf_counter()
    rows = read_bio(data)
    tp = predicted = gold = windows = 0
    comparison = None
    comparison_format = None
    if compare_predictions:
        with compare_predictions.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = set(reader.fieldnames or [])
            if {"tokens", "gold", "pred"} <= columns:
                comparison_format = "bio_tags"
            elif {"sentence", "gold_entities", "predicted_entities"} <= columns:
                comparison_format = "entity_surface_lists"
            else:
                raise ValueError("Saved CSV needs tokens/gold/pred or sentence/gold_entities/predicted_entities columns.")
            comparison = list(reader)
        if len(comparison) != len(rows):
            raise ValueError("Saved predictions and current gold data have different sentence counts.")
    matching_sentences = matching_tags = token_count = 0
    for index, (tokens, tags) in enumerate(rows):
        current = ner.predict_tokens(tokens)
        gs, ps = spans(tags), spans(current["tags"])
        tp += len(gs & ps)
        gold += len(gs)
        predicted += len(ps)
        token_count += len(tokens)
        windows += current["window_count"]
        if comparison is not None:
            previous = comparison[index]
            if comparison_format == "bio_tags":
                if previous["tokens"].split() != tokens or previous["gold"].split() != tags:
                    raise ValueError(f"Saved predictions use different source data at sentence {index}.")
                old = previous["pred"].split()
                if len(old) != len(tags):
                    raise ValueError(f"Saved label count differs at sentence {index}.")
                matching_sentences += old == current["tags"]
                matching_tags += sum(a == b for a, b in zip(old, current["tags"]))
            else:
                gold_surfaces = [" ".join(tokens[a:b]) for a, b in sorted(gs)]
                pred_surfaces = [" ".join(tokens[a:b]) for a, b in sorted(ps)]
                saved_gold = [s.strip() for s in previous["gold_entities"].split("|") if s.strip()]
                saved_pred = [s.strip() for s in previous["predicted_entities"].split("|") if s.strip()]
                if previous["sentence"] != " ".join(tokens) or saved_gold != gold_surfaces:
                    raise ValueError(f"Saved entity CSV uses different source data at sentence {index}.")
                matching_sentences += saved_pred == pred_surfaces
        if (index + 1) % 100 == 0:
            print(f"Evaluated {index + 1}/{len(rows)} sentences", file=sys.stderr, flush=True)
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "executed",
              "model": ner.metadata, "data_file": data.name, "data_sha256": file_sha256(data),
              "sentences": len(rows), "tokens": token_count, "gold_entities": gold,
              "predicted_entities": predicted, "true_positives": tp,
              "precision": precision, "recall": recall,
              "f1": 2 * tp / (predicted + gold) if predicted + gold else 0.0,
              "metric": "exact_entity_micro_precision_recall_f1",
              "alignment": "supplied_dataset_words_first_subword_only",
              "orphan_i_policy": "starts_new_entity_as_in_repository_evaluation",
              "window_count": windows, "elapsed_seconds": round(time.perf_counter() - begin, 3),
              "note": "Model inference was executed. No training or test-set-based model selection."}
    if comparison is not None:
        report["saved_prediction_comparison"] = {
            "file": compare_predictions.name, "sha256": file_sha256(compare_predictions),
            "comparison_format": comparison_format,
            "matching_sentences": matching_sentences, "matching_tags": matching_tags,
            "all_tags_match": matching_tags == token_count if comparison_format == "bio_tags" else None}
        if comparison_format == "entity_surface_lists":
            report["saved_prediction_comparison"].update(
                matching_tags=None, all_entity_surface_lists_match=matching_sentences == len(rows),
                limitation="Saved CSV omits BIO tags and span positions. Only ordered mention text lists can be compared; benchmark F1 above uses actual predicted word spans against gold.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--team-model")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--compare-predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        data = args.data or ROOT / "EDA/data/ncbi_disease" / ("devel.tsv" if args.split == "dev" else "test.tsv")
        ner = DiseaseNER(args.model, team_model=args.team_model, local_files_only=True,
                         device=args.device, cpu_threads=args.cpu_threads)
        report = evaluate(ner, data, compare_predictions=args.compare_predictions)
        output = args.output or HERE / f"ncbi_{args.split}_evaluation.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("sentences", "precision", "recall", "f1")}))
        return 0
    except (CheckpointError, OSError, ValueError, TypeError) as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

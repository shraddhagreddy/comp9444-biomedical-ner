"""Recompute the supplied BioBERT/PubMedBERT evidence without executing notebooks."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spans(labels: list[str]) -> set[tuple[int, int]]:
    result, start = set(), None
    for i, label in enumerate(labels + ["O"]):
        if label not in {"O", "B-Disease", "I-Disease"}:
            raise ValueError(f"Unknown label {label}")
        if label == "O" or label == "B-Disease":
            if start is not None:
                result.add((start, i))
            start = i if label == "B-Disease" else None
        elif start is None:
            start = i
    return result


def recompute_predictions(path: Path) -> dict:
    count = tp = n_gold = n_pred = 0
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            gold, pred = row["gold"].split(), row["pred"].split()
            if len(gold) != len(pred) or len(gold) != len(row["tokens"].split()):
                raise ValueError(f"Label alignment differs in {path.name}, row {count}")
            g, p = spans(gold), spans(pred)
            count += 1
            tp += len(g & p)
            n_gold += len(g)
            n_pred += len(p)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    return {"sentences": count, "gold_entities": n_gold, "predicted_entities": n_pred,
            "true_positives": tp, "precision": precision, "recall": recall,
            "f1": 2 * tp / (n_gold + n_pred) if n_gold + n_pred else 0.0}


def audit(root: Path, archive: Path | None = None) -> dict:
    records = []
    weights = []
    for family in ("BioBERT", "PubMedBERT"):
        directory = root / family
        if not directory.is_dir():
            raise ValueError(f"Not a compatible project root: missing {family}/")
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in (".safetensors", ".bin", ".pt", ".pth"):
                weights.append(path.relative_to(root).as_posix())
        for path in sorted(directory.rglob("*metrics.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if "test" not in data:
                continue
            metric = data.get("best_val_f1", data.get("best_validation_f1"))
            if metric is None:
                continue
            record = {
                "family": family, "run": data.get("tag", "biobert_original_seed42"),
                "metrics_file": path.relative_to(root).as_posix(), "metrics_sha256": sha256(path),
                "validation_f1": metric, "reported_test_f1": data["test"]["test_f1"],
                "seed": data.get("seed", data.get("config", {}).get("seed")),
                "learning_rate": data.get("lr", data.get("config", {}).get("learning_rate")),
                "checkpoint_load_verified": False,
            }
            pred_path = path.with_name(path.name.replace("_metrics.json", "_predictions.csv"))
            if pred_path.suffix == ".csv" and pred_path.is_file():
                recalculated = recompute_predictions(pred_path)
                record["saved_predictions_recomputed"] = recalculated
                record["saved_test_metrics_match"] = all(
                    abs(recalculated[k] - data["test"][f"test_{k}"]) < 1e-10
                    for k in ("precision", "recall", "f1"))
            records.append(record)
    records.sort(key=lambda r: (-r["validation_f1"], r["run"]))
    groups = {}
    for r in records:
        group = r["run"].rsplit("_s", 1)[0] if r["run"] != "biobert_original_seed42" else r["run"]
        groups.setdefault(group, []).append(r)
    aggregates = [{"group": key, "n": len(rows),
                   "mean_validation_f1": mean(r["validation_f1"] for r in rows),
                   "mean_test_f1": mean(r["reported_test_f1"] for r in rows),
                   "population_std_test_f1": pstdev(r["reported_test_f1"] for r in rows)}
                  for key, rows in sorted(groups.items())]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_name": archive.name if archive else None,
        "archive_sha256": sha256(archive) if archive else None,
        "scope": "Full fine-tuned BioBERT/PubMedBERT runs with per-run metrics JSON in the supplied repository",
        "selection_rule": "Highest saved validation entity F1; test F1 is descriptive and not used for selection",
        "preferred_candidate": records[0]["run"] if records else None,
        "actually_load_verified_team_model": None,
        "team_weight_files_in_model_folders": weights,
        "candidates": records, "aggregates": aggregates,
        "limitations": [
            "Metrics and saved prediction checks do not prove that a trained checkpoint can be loaded.",
            "No public model is ranked against the team runs on these incomparable reported results.",
            "Weighted-CE metrics exist as notebook output but separate weighted-CE metrics/weights are absent from the ZIP.",
            "The PubMedBERT README, later notebook outputs and committed JSON files are not numerically identical; this audit uses the committed per-run JSON and CSV evidence.",
            "BERT config/tokenizer files are not weights. PEFT adapter weights are absent. The SVM joblib is outside this BERT-family interface and was not executed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.repo_root, args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"preferred_candidate": report["preferred_candidate"],
                      "team_weight_files": report["team_weight_files_in_model_folders"],
                      "runs_audited": len(report["candidates"])}))


if __name__ == "__main__":
    main()

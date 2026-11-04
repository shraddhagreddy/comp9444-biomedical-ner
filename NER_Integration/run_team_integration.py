"""Run team NER examples, validate offsets/RE payloads, and optionally score NCBI."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if __package__:
    from .checkpoint_utils import CheckpointError, HERE, ROOT, read_manifest, team_candidates
    from .evaluate_checkpoint import evaluate
    from .ner_inference import DiseaseNER, load_samples
    from .prepare_team_checkpoint import prepare
    from .re_interface import to_re_input, to_re_notebook_input
    from .verify_integration import verify
else:
    from checkpoint_utils import CheckpointError, HERE, ROOT, read_manifest, team_candidates
    from evaluate_checkpoint import evaluate
    from ner_inference import DiseaseNER, load_samples
    from prepare_team_checkpoint import prepare
    from re_interface import to_re_input, to_re_notebook_input
    from verify_integration import verify


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--team-model")
    parser.add_argument("--download", action="store_true", help="Fetch the pinned export first; requires repository access")
    parser.add_argument("--evaluate", choices=("none", "dev", "test"), default="none")
    parser.add_argument("--compare-predictions", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--unit-test-report", type=Path)
    args = parser.parse_args(argv)
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "not_executed", "checkpoint_load_verified": False,
              "team_checkpoint_identity_verified": False,
              "new_team_predictions_generated": False,
              "repository": read_manifest()["repository"],
              "scope": "Disease NER and validated disease-entity handoff; RE/QA models are separate"}
    try:
        if args.download:
            if args.model:
                raise ValueError("Use --download with --team-model or the default registry, not --model.")
            candidates = [c for c in team_candidates()
                          if (c["name"] == args.team_model if args.team_model else c.get("repository_directory"))]
            if not candidates:
                raise CheckpointError("No downloadable export matches --team-model.")
            candidate = max(candidates, key=lambda c: c.get("validation_f1") or -1)
            prepare(candidate)
        if args.compare_predictions and args.evaluate == "none":
            raise ValueError("--compare-predictions requires --evaluate dev or test.")
        ner = DiseaseNER(args.model, team_model=args.team_model, local_files_only=True)
        report.update(checkpoint_load_verified=True, model=ner.metadata,
                      team_checkpoint_identity_verified=ner.metadata.get("expected_weight_hash_verified", False))
        samples = load_samples(HERE / "ner_test_sentences.json")
        predictions = [ner.predict(row["text"], row["sentence_id"]) for row in samples]
        handoff = {"schema_version": "1.0", "model": ner.metadata,
                   "sentences": [to_re_input(row) for row in predictions],
                   "relation_extraction_inputs": [to_re_notebook_input(row) for row in predictions],
                   "chemical_entities_supplied": False, "relation_model_executed": False}
        examples_path = args.output_dir / "ner_examples.team.json"
        document = ner.document(predictions)
        canonical_path = args.output_dir / "ner_examples.json"
        public_path = args.output_dir / "ner_examples.public.json"
        if canonical_path.exists() and not public_path.exists():
            previous = json.loads(canonical_path.read_text(encoding="utf-8"))
            if previous.get("model", {}).get("source_kind") == "public_ncbi_demo_not_team_checkpoint":
                public_path.write_bytes(canonical_path.read_bytes())
        write_json(examples_path, document)
        write_json(canonical_path, document)
        write_json(args.output_dir / "re_inputs.team.json", handoff)
        report.update(new_team_predictions_generated=True, examples=len(predictions),
                      entity_spans=sum(len(row["entities"]) for row in predictions),
                      re_handoff_payloads_valid=True, default_examples_file="ner_examples.json")
        validation = verify(None, examples_path, args.unit_test_report,
                            model_path=args.model, team_model=args.team_model)
        write_json(args.output_dir / "validation_report.team.json", validation)
        report["offline_predictions_reproduced"] = True
        if args.evaluate != "none":
            data = ROOT / "EDA/data/ncbi_disease" / ("devel.tsv" if args.evaluate == "dev" else "test.tsv")
            metrics = evaluate(ner, data, compare_predictions=args.compare_predictions)
            write_json(args.output_dir / f"ncbi_{args.evaluate}_evaluation.json", metrics)
            report["ncbi_evaluation"] = {k: metrics[k] for k in ("sentences", "precision", "recall", "f1")}
            report["ncbi_evaluation"]["split"] = args.evaluate
        report["status"] = "completed"
        print(f"NER integration completed: {report['examples']} examples, {report['entity_spans']} disease mentions.")
        code = 0
    except (CheckpointError, OSError, ValueError, TypeError) as exc:
        report.update(status="blocked", error=str(exc))
        print(f"Integration error: {exc}", file=sys.stderr)
        code = 2
    write_json(args.output_dir / "integration_status.json", report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

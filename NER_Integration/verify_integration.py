"""Re-run a selected checkpoint offline and verify saved NER/RE output integrity."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
import xml.etree.ElementTree as ET

if __package__:
    from .checkpoint_utils import CheckpointError, file_sha256
    from .ner_inference import DiseaseNER, HERE, load_samples, read_manifest
    from .re_interface import to_re_input, to_re_notebook_input
else:
    from checkpoint_utils import CheckpointError, file_sha256
    from ner_inference import DiseaseNER, HERE, load_samples, read_manifest
    from re_interface import to_re_input, to_re_notebook_input


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(cache_dir: Path | None, examples: Path, unit_test_report: Path | None = None,
           *, model_path: Path | None = None, team_model: str | None = None,
           public_demo: bool = False, samples_path: Path | None = None) -> dict:
    begin = time.perf_counter()
    cache_dir = cache_dir or HERE / ".cache/huggingface"
    ner = DiseaseNER(model_path, team_model=team_model, public_demo=public_demo,
                     local_files_only=True, cache_dir=cache_dir)
    samples = load_samples(samples_path or HERE / "ner_test_sentences.json")
    saved = json.loads(examples.read_text(encoding="utf-8"))
    current = [ner.predict(s["text"], s["sentence_id"]) for s in samples]
    require(saved.get("prediction_status") == "executed", "Saved examples were not marked executed.")
    for key in ("model_id", "source_kind", "revision"):
        require(saved["model"].get(key) == ner.metadata.get(key), f"Different model identity: {key}")
    if "checkpoint_files" in ner.metadata:
        require(saved["model"].get("checkpoint_files") == ner.metadata["checkpoint_files"],
                "Saved examples were produced by different local weight files.")
    require(len(saved["predictions"]) == len(current), "Example count changed.")
    max_difference = 0.0
    for actual, previous in zip(current, saved["predictions"]):
        to_re_input(actual)
        to_re_input(previous)
        to_re_notebook_input(actual)
        require(actual["text"] == previous["text"], "Original text changed.")
        require(actual["sentence_id"] == previous["sentence_id"], "Sentence ID changed.")
        require(len(actual["entities"]) == len(previous["entities"]), "Entity count changed.")
        for a, b in zip(actual["entities"], previous["entities"]):
            require({k: v for k, v in a.items() if k != "confidence"} ==
                    {k: v for k, v in b.items() if k != "confidence"}, "Entity spans changed.")
            difference = abs(a["confidence"] - b["confidence"])
            max_difference = max(difference, max_difference)
            require(difference <= 1e-5, "Confidence changed beyond tolerance.")
    require(ner.predict("")["entities"] == [], "Empty input produced an entity.")
    require(ner.predict("  \n\t")["entities"] == [], "Whitespace input produced an entity.")

    long_text = "This is a neutral observation. " * 120 + "The patient has lung cancer and diabetes."
    long_result = ner.predict(long_text, "long_text_smoke_test")
    to_re_input(long_result)
    require(long_result["window_count"] > 1, "Long input did not use multiple windows.")
    tail_start = len(long_text) - len("The patient has lung cancer and diabetes.")
    tail_mentions = [e for e in long_result["entities"] if e["start"] >= tail_start]

    weight_files = ner.metadata.get("checkpoint_files")
    if public_demo:
        from huggingface_hub import hf_hub_download
        demo = read_manifest()["public_demo"]
        path = Path(hf_hub_download(demo["model_id"], "model.safetensors",
                                   revision=demo["revision"], cache_dir=str(cache_dir) if cache_dir else None,
                                   local_files_only=True))
        weight_files = [{"file": "model.safetensors", "bytes": path.stat().st_size,
                         "sha256": file_sha256(path)}]
    unit_summary = None
    if unit_test_report:
        suites = ET.parse(unit_test_report).getroot()
        unit_summary = {key: sum(int(s.attrib.get(key, 0)) for s in suites.iter("testsuite"))
                        for key in ("tests", "failures", "errors", "skipped")}
        require(unit_summary["tests"] > 0 and unit_summary["failures"] == unit_summary["errors"] == 0,
                "Unit test report is empty or contains failures.")
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "environment": {"python": platform.python_version(), "os": platform.system(),
                        "machine": platform.machine()},
        "model": ner.metadata, "weight_files": weight_files,
        "offline_real_model_rerun": True, "examples_checked": len(current),
        "entity_spans_checked": sum(len(p["entities"]) for p in current),
        "all_offsets_equal_original_text_slices": True, "all_re_handoff_payloads_valid": True,
        "teammate_re_argument_schema_verified": True, "relation_model_executed": False,
        "saved_prediction_spans_reproduced": True, "max_confidence_difference": max_difference,
        "empty_and_whitespace_inputs_passed": True,
        "long_text": {"characters": len(long_text), "window_count": long_result["window_count"],
                      "tail_mentions": tail_mentions},
        "unit_tests": unit_summary, "elapsed_seconds": round(time.perf_counter() - begin, 3),
        "team_checkpoint_inference_verified": ner.metadata["source_kind"] == "team_repository_checkpoint",
        "not_verified": ["Original model training", "GPU/macOS/Linux execution",
                         "RE model execution or relation accuracy"],
        "quality_note": "Real checkpoint inference only. Authored examples have no gold labels and are not an accuracy benchmark. Tiny/scripted fixtures are used only in unit tests. NCBI gold-data evaluation is a separate command.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--team-model")
    source.add_argument("--public-demo", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=HERE / ".cache/huggingface")
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--unit-test-report", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "validation_report.json")
    args = parser.parse_args(argv)
    try:
        public_examples = HERE / "ner_examples.public.json"
        examples = args.examples or (public_examples if args.public_demo and public_examples.exists()
                                    else HERE / ("ner_examples.json" if args.public_demo else "ner_examples.team.json"))
        report = verify(args.cache_dir, examples, args.unit_test_report, model_path=args.model,
                        team_model=args.team_model, public_demo=args.public_demo, samples_path=args.samples)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in
                          ("status", "examples_checked", "entity_spans_checked", "max_confidence_difference")}))
        return 0
    except (CheckpointError, OSError, ValueError, TypeError) as exc:
        print(f"Verification error: {exc}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

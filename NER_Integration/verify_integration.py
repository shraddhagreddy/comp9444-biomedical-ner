"""Re-run the pinned public demo offline and validate the saved RE handoff contract."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import xml.etree.ElementTree as ET

if __package__:
    from .ner_inference import DiseaseNER, HERE, load_samples, read_manifest
    from .re_interface import to_re_input
else:
    from ner_inference import DiseaseNER, HERE, load_samples, read_manifest
    from re_interface import to_re_input


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(cache_dir: Path, examples: Path, unit_test_report: Path | None = None) -> dict:
    from huggingface_hub import hf_hub_download

    begin = time.perf_counter()
    ner = DiseaseNER(public_demo=True, local_files_only=True, cache_dir=cache_dir)
    samples = load_samples(HERE / "ner_test_sentences.json")
    saved = json.loads(examples.read_text(encoding="utf-8"))
    current = [ner.predict(s["text"], s["sentence_id"]) for s in samples]
    assert saved["prediction_status"] == "executed"
    assert saved["model"]["source_kind"] == "public_ncbi_demo_not_team_checkpoint"
    assert saved["model"]["model_id"] == ner.metadata["model_id"]
    assert saved["model"]["revision"] == ner.metadata["revision"]
    assert len(saved["predictions"]) == len(current) == 18
    max_difference = 0.0
    for actual, previous in zip(current, saved["predictions"]):
        to_re_input(actual)
        to_re_input(previous)
        assert actual["text"] == previous["text"]
        assert actual["sentence_id"] == previous["sentence_id"]
        assert len(actual["entities"]) == len(previous["entities"])
        for a, b in zip(actual["entities"], previous["entities"]):
            assert {k: v for k, v in a.items() if k != "confidence"} == {
                k: v for k, v in b.items() if k != "confidence"}
            difference = abs(a["confidence"] - b["confidence"])
            max_difference = max(difference, max_difference)
            assert difference <= 1e-5
    assert current[16]["entities"] == []  # authored negative control, not an accuracy score
    assert ner.predict("")["entities"] == []
    assert ner.predict("  \n\t")["entities"] == []

    long_text = "This is a neutral observation. " * 120 + "The patient has lung cancer and diabetes."
    long_result = ner.predict(long_text, "long_text_smoke_test")
    to_re_input(long_result)
    assert long_result["window_count"] > 1
    tail_start = len(long_text) - len("The patient has lung cancer and diabetes.")
    tail_mentions = [e for e in long_result["entities"] if e["start"] >= tail_start]
    assert {e["text"] for e in tail_mentions} >= {"lung cancer", "diabetes"}

    demo = read_manifest()["public_demo"]
    model_path = Path(hf_hub_download(demo["model_id"], "model.safetensors",
                                    revision=demo["revision"], cache_dir=str(cache_dir),
                                    local_files_only=True))
    unit_summary = None
    if unit_test_report:
        suites = ET.parse(unit_test_report).getroot()
        unit_summary = {key: sum(int(s.attrib.get(key, 0)) for s in suites.iter("testsuite"))
                        for key in ("tests", "failures", "errors", "skipped")}
        assert unit_summary["tests"] > 0 and unit_summary["failures"] == unit_summary["errors"] == 0

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed", "environment": {"python": platform.python_version(),
                                               "os": platform.system(), "machine": platform.machine()},
        "model": ner.metadata,
        "model_weights_bytes": model_path.stat().st_size,
        "model_weights_sha256": file_sha256(model_path),
        "offline_real_model_rerun": True,
        "examples_checked": len(current),
        "entity_spans_checked": sum(len(p["entities"]) for p in current),
        "all_offsets_equal_original_text_slices": True,
        "all_re_handoff_payloads_valid": True,
        "saved_prediction_spans_reproduced": True,
        "max_confidence_difference": max_difference,
        "empty_and_whitespace_inputs_passed": True,
        "long_text": {"characters": len(long_text), "window_count": long_result["window_count"],
                      "tail_mentions": tail_mentions},
        "unit_tests": unit_summary,
        "elapsed_seconds": round(time.perf_counter() - begin, 3),
        "team_best_checkpoint_inference_verified": False,
        "not_verified": ["Missing team checkpoints", "Original training reproduction",
                         "NCBI benchmark accuracy of this public model", "GPU/macOS/Linux execution",
                         "RE model execution or relation accuracy"],
        "quality_note": "No manually invented predictions or confidence scores. These 18 examples have no gold annotations and are not a quantitative benchmark. Scripted/random test fixtures are used only in the offline unit tests.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=HERE / ".cache" / "huggingface")
    parser.add_argument("--examples", type=Path, default=HERE / "ner_examples.json")
    parser.add_argument("--unit-test-report", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "validation_report.json")
    args = parser.parse_args()
    report = verify(args.cache_dir, args.examples, args.unit_test_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("status", "examples_checked", "entity_spans_checked", "max_confidence_difference")}))


if __name__ == "__main__":
    main()

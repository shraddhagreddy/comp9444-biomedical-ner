"""Checkpoint wiring tests; tiny weights/scripted labels are never demonstration results."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from NER_Integration.checkpoint_utils import (CheckpointError, file_sha256,
                                             inspect_checkpoint, resolve_team_checkpoint)
from NER_Integration.evaluate_checkpoint import evaluate, read_bio
from NER_Integration.ner_inference import DiseaseNER
from NER_Integration.prepare_team_checkpoint import install_export
from NER_Integration.re_interface import to_re_input, to_re_notebook_input
from test_ner import checkpoint, ner  # Shared tiny fixture and deliberately scripted logits.


def test_lfs_pointer_is_not_a_model(checkpoint, tmp_path):
    shutil.copytree(checkpoint, tmp_path, dirs_exist_ok=True)
    pointer = ("version https://git-lfs.github.com/spec/v1\r\n"
               "oid sha256:" + "a" * 64 + "\r\nsize 430911284\r\n")
    (tmp_path / "model.safetensors").write_bytes(pointer.encode())
    report = inspect_checkpoint(tmp_path)
    assert report["status"] == "git_lfs_pointer"
    assert report["weight_files"] == []
    assert report["git_lfs_pointers"][0]["size"] == 430911284
    with pytest.raises(CheckpointError, match="Git LFS"):
        DiseaseNER(tmp_path, local_files_only=True)


def test_registered_hash_must_match(checkpoint):
    assert inspect_checkpoint(checkpoint, expected_sha256="0" * 64)["status"] == "hash_mismatch"
    expected = file_sha256(checkpoint / "model.safetensors")
    assert inspect_checkpoint(checkpoint, expected_sha256=expected)["expected_weight_hash_verified"]


def test_choose_complete_model_by_validation_not_test(checkpoint, tmp_path):
    shutil.copytree(checkpoint, tmp_path / "ready")
    records = [
        {"name": "missing_high_validation", "validation_f1": .99, "search_directories": ["missing"]},
        {"name": "ready", "validation_f1": .8, "reported_test_f1": .1, "search_directories": ["ready"]},
        {"name": "lower_validation", "validation_f1": .7, "reported_test_f1": .99, "search_directories": ["ready"]},
    ]
    manifest = {"team_models": records}
    path, record = resolve_team_checkpoint(manifest=manifest, root=tmp_path)
    assert record["name"] == "ready" and path == tmp_path / "ready"
    with pytest.raises(CheckpointError, match="Unknown"):
        resolve_team_checkpoint("unknown", manifest=manifest, root=tmp_path)


def test_missing_shard_and_index_path_escape(checkpoint, tmp_path):
    shutil.copytree(checkpoint, tmp_path, dirs_exist_ok=True)
    (tmp_path / "model.safetensors").unlink()
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"classifier.weight": "missing.safetensors"}}))
    assert "Missing weight shard" in " ".join(inspect_checkpoint(tmp_path)["issues"])
    index.write_text(json.dumps({"weight_map": {"classifier.weight": "../outside.safetensors"}}))
    assert "outside" in " ".join(inspect_checkpoint(tmp_path)["issues"])


def test_dataset_word_alignment_keeps_one_label_per_supplied_word(ner):
    output = ner.predict_tokens(["lung", "cancer", "and", "diabetes", "."])
    assert output["tags"] == ["B-Disease", "I-Disease", "O", "B-Disease", "O"]
    # Punctuation inside a supplied word gets the same word ID, matching training alignment.
    assert ner.predict_tokens(["lung-cancer"])["tags"] == ["B-Disease"]
    assert ner.predict_tokens([])["tags"] == []
    with pytest.raises(TypeError):
        ner.predict_tokens([""])


def test_bio_evaluator_counts_exact_entities_and_compares_labels(ner, tmp_path):
    import csv
    data = tmp_path / "test.tsv"
    data.write_text("lung\tB-Disease\ncancer\tI-Disease\n\npatient\tO\n", encoding="utf-8")
    previous = tmp_path / "predictions.csv"
    with previous.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["tokens", "gold", "pred"])
        writer.writeheader()
        writer.writerows([{"tokens": "lung cancer", "gold": "B-Disease I-Disease", "pred": "B-Disease I-Disease"},
                          {"tokens": "patient", "gold": "O", "pred": "O"}])
    report = evaluate(ner, data, compare_predictions=previous)
    assert report["true_positives"] == report["gold_entities"] == 1
    assert report["f1"] == 1.0 and report["saved_prediction_comparison"]["all_tags_match"]
    data.write_text("bad\tB-Chemical\n", encoding="utf-8")
    with pytest.raises(ValueError, match="BIO"):
        read_bio(data)


def test_local_import_verifies_weights_and_preserves_source(checkpoint, tmp_path):
    candidate = {"name": "tiny_infrastructure_fixture", "training_dataset": "synthetic unit fixture",
                 "weights_sha256": file_sha256(checkpoint / "model.safetensors")}
    destination = tmp_path / "installed"
    report = install_export(checkpoint, destination, candidate)
    assert report["expected_weight_hash_verified"] and not report["checkpoint_load_verified"]
    assert (checkpoint / "model.safetensors").exists()
    assert install_export(checkpoint, destination, candidate)["expected_weight_hash_verified"]


def test_cli_writes_actual_predictions_and_validated_re_payload(checkpoint, tmp_path):
    script = Path(__file__).resolve().parents[1] / "ner_inference.py"
    output, payload = tmp_path / "ner.json", tmp_path / "re.json"
    result = subprocess.run([sys.executable, str(script), "--model", str(checkpoint),
                             "--text", "lung cancer", "--output", str(output),
                             "--re-output", str(payload)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    document = json.loads(output.read_text(encoding="utf-8"))
    handoff = json.loads(payload.read_text(encoding="utf-8"))
    assert handoff["sentences"][0] == to_re_input(document["predictions"][0])
    assert document["model"]["source_kind"] == "user_supplied_checkpoint_training_provenance_unverified"
    assert document["model"]["checkpoint_files"][0]["sha256"] == file_sha256(checkpoint / "model.safetensors")


def test_registered_cased_model_refuses_lowercasing_tokenizer(checkpoint, monkeypatch):
    import NER_Integration.ner_inference as module
    candidate = {"weights_sha256": file_sha256(checkpoint / "model.safetensors"),
                 "training_dataset": "synthetic unit fixture", "do_lower_case": False}
    monkeypatch.setattr(module, "registered_candidate", lambda *unused: candidate)
    with pytest.raises(CheckpointError, match="casing"):
        DiseaseNER(checkpoint, local_files_only=True)


def test_verification_rejects_different_saved_model(ner, tmp_path, monkeypatch):
    import NER_Integration.verify_integration as module
    monkeypatch.setattr(module, "DiseaseNER", lambda *args, **kwargs: ner)
    samples, examples = tmp_path / "samples.json", tmp_path / "examples.json"
    samples.write_text(json.dumps(["lung cancer", "patient"]), encoding="utf-8")
    saved = ner.document(ner.predict_many(["lung cancer", "patient"]))
    saved["model"] = dict(saved["model"], model_id="a_different_checkpoint")
    examples.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="Different model identity"):
        module.verify(None, examples, samples_path=samples)


def test_failed_preparation_creates_status_report_not_predictions(tmp_path):
    from NER_Integration.prepare_team_checkpoint import main
    output = tmp_path / "download.json"
    assert main(["--team-model", "unknown", "--report", str(output)]) == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "blocked" and not report["checkpoint_load_verified"]
    assert "predictions" not in report


def test_integration_runner_records_actual_execution(checkpoint, tmp_path):
    from NER_Integration.run_team_integration import main
    # Tiny random fixture verifies the complete wiring, not disease recognition quality.
    public_fixture = {"model": {"source_kind": "public_ncbi_demo_not_team_checkpoint"},
                      "test_only_marker": True, "predictions": []}
    (tmp_path / "ner_examples.json").write_text(json.dumps(public_fixture), encoding="utf-8")
    assert main(["--model", str(checkpoint), "--output-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "integration_status.json").read_text(encoding="utf-8"))
    assert report["status"] == "completed" and report["checkpoint_load_verified"]
    assert report["offline_predictions_reproduced"]
    assert not report["team_checkpoint_identity_verified"]
    assert report["model"]["source_kind"] == "user_supplied_checkpoint_training_provenance_unverified"
    examples = json.loads((tmp_path / "ner_examples.team.json").read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "ner_examples.json").read_text(encoding="utf-8")) == examples
    assert json.loads((tmp_path / "ner_examples.public.json").read_text(encoding="utf-8")) == public_fixture
    handoff = json.loads((tmp_path / "re_inputs.team.json").read_text(encoding="utf-8"))
    assert [to_re_input(p) for p in examples["predictions"]] == handoff["sentences"]


def test_integration_runner_failure_does_not_create_predictions(tmp_path):
    from NER_Integration.run_team_integration import main
    assert main(["--model", str(tmp_path / "absent"), "--output-dir", str(tmp_path)]) == 2
    report = json.loads((tmp_path / "integration_status.json").read_text(encoding="utf-8"))
    assert report["status"] == "blocked" and not report["new_team_predictions_generated"]
    assert not (tmp_path / "ner_examples.team.json").exists()


def test_adapter_matches_actual_teammate_candidate_builder(ner):
    import ast
    from types import SimpleNamespace
    notebook = Path(__file__).resolve().parents[2] / "RelationExtraction/relation_extraction.ipynb"
    if not notebook.is_file():
        pytest.skip("Teammate RE notebook is outside this standalone integration package")
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if "def build_candidates" in "".join(c.get("source", [])))
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"mark", "build_candidates"}]
    # Compile only the existing pure candidate functions, never training/model cells.
    namespace = {"splitter": SimpleNamespace(span_tokenize=lambda text: [(0, len(text))])}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(notebook), "exec"), namespace)
    text = "aspirin and lung cancer."
    prediction = ner.predict(text)
    arguments = to_re_notebook_input(prediction, [
        {"text": "aspirin", "type": "Chemical", "start": 0, "end": 7}], pmid="unit_test")
    candidates = namespace["build_candidates"]({"text": arguments["text"], "pmid": arguments["pmid"]},
                                              arguments["entities"])
    assert len(candidates) == 1
    assert candidates[0]["text"] == "[CHEM] aspirin [/CHEM] and [DIS] lung cancer [/DIS]."
    assert candidates[0]["label"] is None
    assert namespace["build_candidates"]({"text": text, "pmid": "unit_test"},
                                          to_re_notebook_input(prediction)["entities"]) == []


def test_adapter_rejects_chemical_offsets_from_different_text(ner):
    prediction = ner.predict("aspirin and lung cancer.")
    with pytest.raises(ValueError, match="same original text"):
        to_re_notebook_input(prediction, [{"text": "aspirin", "type": "Chemical", "start": 1, "end": 8}])


def test_bio_evaluator_accepts_teammate_entity_surface_csv(ner, tmp_path):
    import csv
    data = tmp_path / "test.tsv"
    data.write_text("lung\tB-Disease\ncancer\tI-Disease\n\npatient\tO\n", encoding="utf-8")
    previous = tmp_path / "predictions.csv"
    with previous.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sentence", "gold_entities", "predicted_entities"])
        writer.writeheader()
        writer.writerows([{"sentence": "lung cancer", "gold_entities": "lung cancer", "predicted_entities": "lung cancer"},
                          {"sentence": "patient", "gold_entities": "", "predicted_entities": ""}])
    report = evaluate(ner, data, compare_predictions=previous)
    assert report["f1"] == 1.0
    comparison = report["saved_prediction_comparison"]
    assert comparison["all_entity_surface_lists_match"] and comparison["matching_sentences"] == 2
    assert comparison["all_tags_match"] is None

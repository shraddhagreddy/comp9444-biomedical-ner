"""Offline infrastructure tests. Tiny/random and scripted logits are NOT demo predictions."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from NER_Integration.ner_inference import (CheckpointError, DiseaseNER, Word,
                                         canonical_labels, extract_entities,
                                         group_words, load_samples, merge_bio, word_windows)
from NER_Integration.re_interface import to_re_input


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_test_checkpoint")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "patient", "has", "lung",
             "can", "##cer", "and", "diabetes", ".", "the", "no", "evidence", "of"]
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(path)
    labels = {0: "O", 1: "B-Disease", 2: "I-Disease"}
    torch.manual_seed(7)
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=512,
                        id2label=labels, label2id={v: k for k, v in labels.items()})
    BertForTokenClassification(config).save_pretrained(path)
    return path


class ScriptedLogits(nn.Module):
    """Deliberately label ##cer O so tests catch accidental all-subword decoding."""
    def __init__(self, tokenizer, orphan=False):
        super().__init__()
        self.ids = {w: tokenizer.convert_tokens_to_ids(w) for w in ("lung", "can", "diabetes")}
        self.seen_lengths = []
        self.orphan = orphan

    def forward(self, input_ids, **unused):
        from types import SimpleNamespace
        self.seen_lengths.append(input_ids.shape[1])
        labels = torch.zeros_like(input_ids)
        labels[input_ids == self.ids["lung"]] = 2 if self.orphan else 1
        labels[input_ids == self.ids["can"]] = 2
        labels[input_ids == self.ids["diabetes"]] = 1
        logits = torch.zeros((*input_ids.shape, 3), device=input_ids.device)
        logits.scatter_(-1, labels.unsqueeze(-1), 8.0)
        return SimpleNamespace(logits=logits)


@pytest.fixture
def ner(checkpoint):
    model = DiseaseNER(checkpoint, local_files_only=True, max_length=16, stride=5)
    model.model = ScriptedLogits(model.tokenizer)
    return model


def test_original_offsets_subwords_and_repeated_surface(ner):
    text = "🧬  lung  cancer and lung cancer.\n"
    result = ner.predict(text)
    assert [(e["text"], e["start"], e["end"]) for e in result["entities"]] == [
        ("lung  cancer", 3, 15), ("lung cancer", 20, 31)]
    assert result["text"] == text
    assert all(text[e["start"]:e["end"]] == e["text"] for e in result["entities"])
    assert to_re_input(result)["entities"] == result["entities"]


def test_long_input_covers_tail_and_no_duplicates(ner):
    text = "patient has " * 140 + "lung cancer and diabetes."
    result = ner.predict(text)
    assert result["window_count"] > 2
    assert [e["text"] for e in result["entities"]] == ["lung cancer", "diabetes"]
    assert result["entities"][0]["start"] == 1680
    assert max(ner.model.seen_lengths) <= 16


def test_single_window_boundary_entity_is_merged(ner):
    # First window ends after 'lung', next window overlaps; no duplicate mention.
    text = "patient " * 13 + "lung cancer."
    assert [e["text"] for e in ner.predict(text)["entities"]] == ["lung cancer"]


def test_orphan_i_rule_is_disclosed(ner):
    ner.model = ScriptedLogits(ner.tokenizer, orphan=True)
    result = ner.predict("lung cancer")
    assert result["entities"][0]["text"] == "lung cancer"
    assert "orphan" in result["warnings"][0]


@pytest.mark.parametrize("text", ["", "  \n\t", "the patient."])
def test_empty_and_negative_inputs(ner, text):
    assert ner.predict(text)["entities"] == []


def test_invalid_input_types(ner):
    with pytest.raises(TypeError):
        ner.predict(None)
    with pytest.raises(TypeError):
        ner.predict_many("lung cancer")
    with pytest.raises(ValueError):
        ner.predict("lung cancer", "")


def test_simple_function_and_batch(ner):
    assert extract_entities("diabetes", recognizer=ner)[0]["text"] == "diabetes"
    assert [p["sentence_id"] for p in ner.predict_many(["diabetes", "lung cancer"])] == ["s001", "s002"]


def test_confidence_definition_and_filter():
    words = [Word(0, 1, 0, 4), Word(1, 2, 5, 11)]
    entities, count = merge_bio("lung cancer", words, [("B-Disease", 0.9), ("I-Disease", 0.7)])
    assert entities[0]["confidence"] == 0.8 and count == 0
    assert merge_bio("lung cancer", words, [("B-Disease", 0.9), ("I-Disease", 0.7)], .81)[0] == []


def test_adjacent_b_tags_do_not_merge():
    words = [Word(0, 1, 0, 6), Word(1, 2, 7, 15)]
    entities, _ = merge_bio("asthma diabetes", words, [("B-Disease", .9), ("B-Disease", .8)])
    assert [e["text"] for e in entities] == ["asthma", "diabetes"]


def test_label_order_is_explicit():
    assert canonical_labels({0: "I-Disease", 1: "O", 2: "B-Disease"}, 3)[1] == "O"
    with pytest.raises(CheckpointError):
        canonical_labels({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}, 3)
    with pytest.raises(CheckpointError):
        canonical_labels({0: "O", 1: "B-Gene", 2: "I-Gene"}, 3)


@pytest.mark.parametrize("kwargs", [{"min_confidence": float("nan")}, {"min_confidence": -1},
                                    {"max_length": 900}, {"stride": 254}, {"cpu_threads": 0}])
def test_invalid_options_fail_before_load(kwargs):
    with pytest.raises(ValueError):
        DiseaseNER(**kwargs)


def test_word_window_coverage():
    words = [Word(i * 2, i * 2 + 2, i * 4, i * 4 + 3) for i in range(29)]
    windows = word_windows(words, 10, 3)
    assert set(i for a, b in windows for i in range(a, b)) == set(range(29))
    assert all(words[b - 1].token_end - words[a].first_token <= 10 for a, b in windows)
    assert word_windows(words[:2], 4, 0) == [(0, 2)]
    with pytest.raises(ValueError):
        word_windows([Word(0, 20, 0, 10)], 10, 3)


def test_zero_stride_still_covers_all_text(checkpoint):
    ner = DiseaseNER(checkpoint, max_length=8, stride=0, local_files_only=True)
    ner.model = ScriptedLogits(ner.tokenizer)
    result = ner.predict("patient " * 12 + "lung cancer")
    assert result["entities"][0]["text"] == "lung cancer"


def test_grouping_uses_all_subword_offsets():
    assert group_words([(0, 3), (3, 6)], [0, 0]) == [Word(0, 2, 0, 6)]


def test_missing_checkpoint_and_weights_fail(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        DiseaseNER(tmp_path / "absent")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(CheckpointError, match="no model weights"):
        DiseaseNER(tmp_path)


def test_incomplete_classifier_is_not_silently_random(checkpoint, tmp_path):
    import shutil
    from safetensors.torch import load_file, save_file
    for path in checkpoint.iterdir():
        shutil.copy2(path, tmp_path / path.name)
    weights = {name: tensor.clone() for name, tensor in
               load_file(str(tmp_path / "model.safetensors")).items()}
    del weights["classifier.weight"]
    save_file(weights, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(CheckpointError, match="newly initialized"):
        DiseaseNER(tmp_path, local_files_only=True)


def test_base_language_model_rejected(checkpoint, tmp_path):
    import shutil
    shutil.copytree(checkpoint, tmp_path, dirs_exist_ok=True)
    config = json.loads((tmp_path / "config.json").read_text())
    config["architectures"] = ["BertForMaskedLM"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(CheckpointError, match="not a base LM"):
        DiseaseNER(tmp_path, local_files_only=True)


def test_actual_local_model_forward_loads(checkpoint):
    # The randomly initialised tiny checkpoint tests loading only, not NER quality.
    ner = DiseaseNER(checkpoint, local_files_only=True)
    output = ner.predict("lung cancer")
    assert output["window_count"] == 1
    assert ner.metadata["missing_weight_keys"] == []


def test_re_contract_rejects_corrupted_offsets(ner):
    prediction = ner.predict("lung cancer")
    prediction["entities"][0]["end"] -= 1
    with pytest.raises(ValueError, match="does not match"):
        to_re_input(prediction)


def test_sample_input_validation(tmp_path):
    p = tmp_path / "samples.json"
    p.write_text(json.dumps([{"sentence_id": "s1", "text": "a"}, {"sentence_id": "s1", "text": "b"}]))
    with pytest.raises(ValueError, match="unique"):
        load_samples(p)


def test_cli_missing_team_checkpoint_never_writes_fake_predictions(tmp_path):
    import shutil
    # Isolate the default registry so this stays valid after real team models arrive.
    source = Path(__file__).resolve().parents[1]
    component = tmp_path / "NER_Integration"
    component.mkdir()
    for name in ("ner_inference.py", "checkpoint_utils.py", "model_manifest.json"):
        shutil.copy2(source / name, component / name)
    script = component / "ner_inference.py"
    result = subprocess.run([sys.executable, str(script), "--text", "diabetes",
                             "--output", str(tmp_path / "result.json")], capture_output=True, text=True)
    assert result.returncode == 2
    assert "team checkpoint" in result.stderr
    assert not (tmp_path / "result.json").exists()

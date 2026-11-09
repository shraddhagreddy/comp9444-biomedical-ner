"""Disease-only BERT inference with original-text offsets and explicit provenance.

Examples from repository root:
    python -m NER_Integration.ner_inference --public-demo --text "Lung cancer recurred."
    python NER_Integration/ner_inference.py --model ./saved_ner --text "Lung cancer recurred."

No base-language-model or public-model fallback is performed implicitly.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

if __package__:
    from .checkpoint_utils import (CheckpointError, inspect_checkpoint,
                                   read_manifest, registered_candidate, resolve_team_checkpoint)
else:
    from checkpoint_utils import (CheckpointError, inspect_checkpoint,
                                  read_manifest, registered_candidate, resolve_team_checkpoint)

HERE = Path(__file__).resolve().parent
LABELS = {"O", "B-Disease", "I-Disease"}


def canonical_labels(mapping: Mapping, num_labels: int) -> dict[int, str]:
    """Never infer BIO semantics from LABEL_0/1/2 or classifier tensor order."""
    labels = {int(k): str(v) for k, v in mapping.items()}
    aliases = {"o": "O", "b-disease": "B-Disease", "i-disease": "I-Disease"}
    labels = {i: aliases.get(label.lower(), label) for i, label in labels.items()}
    if num_labels != 3 or set(labels) != {0, 1, 2} or set(labels.values()) != LABELS:
        raise CheckpointError(
            "Expected an explicit three-class O/B-Disease/I-Disease label mapping. "
            "For generic labels, supply --label-map only after checking the training label order."
        )
    return labels


@dataclass(frozen=True)
class Word:
    first_token: int
    token_end: int
    start: int
    end: int


def group_words(offsets: list, word_ids: list) -> list[Word]:
    """Use tokenizer alignment; do not find decoded words with str.find()."""
    words: list[Word] = []
    previous = None
    for i, (wid, (start, end)) in enumerate(zip(word_ids, offsets)):
        if wid is None or end <= start:
            raise ValueError("Unexpected unaligned token in the text encoding.")
        if wid != previous:
            words.append(Word(i, i + 1, start, end))
        else:
            old = words[-1]
            words[-1] = Word(old.first_token, i + 1, old.start, end)
        previous = wid
    return words


def word_windows(words: list[Word], capacity: int, stride: int) -> list[tuple[int, int]]:
    """Cover every word; overlap by up to stride subtokens without cutting a word."""
    if capacity < 1 or not 0 <= stride < capacity:
        raise ValueError("stride must satisfy 0 <= stride < max_length - 2.")
    if any(w.token_end - w.first_token > capacity for w in words):
        raise ValueError("One tokenizer word exceeds the window capacity; increase max_length.")
    windows, start = [], 0
    while start < len(words):
        end = start + 1
        while end < len(words) and words[end].token_end - words[start].first_token <= capacity:
            end += 1
        windows.append((start, end))
        if end == len(words):
            break
        next_start, overlap = end, 0
        while next_start > start + 1:
            w = words[next_start - 1]
            size = w.token_end - w.first_token
            if overlap + size > stride:
                break
            next_start -= 1
            overlap += size
        start = next_start
    return windows


def merge_bio(text: str, words: list[Word], predictions: list[tuple[str, float]],
              min_confidence: float = 0.0) -> tuple[list[dict], int]:
    """Decode BIO; an orphan I starts a mention, as in the source notebooks."""
    if len(words) != len(predictions):
        raise ValueError("Missing word predictions.")
    entities: list[dict] = []
    active: list[tuple[Word, float]] = []
    orphan_count = 0

    def flush() -> None:
        if not active:
            return
        start, end = active[0][0].start, active[-1][0].end
        confidence = sum(score for _, score in active) / len(active)
        if confidence >= min_confidence:
            entities.append({"entity_id": f"E{len(entities) + 1:04d}", "label": "Disease",
                             "text": text[start:end], "start": start, "end": end,
                             "confidence": round(confidence, 8)})
        active.clear()

    for word, (label, score) in zip(words, predictions):
        if label not in LABELS or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid BIO prediction or confidence.")
        if label in ("O", "B-Disease"):
            flush()
        if label == "I-Disease" and not active:
            orphan_count += 1
        if label != "O":
            active.append((word, score))
    flush()
    return entities, orphan_count


class DiseaseNER:
    """Load once and reuse. Supports full BioBERT/PubMedBERT/BERT NER checkpoints."""

    def __init__(self, model_path: str | Path | None = None, *, public_demo: bool = False,
                 team_model: str | None = None,
                 revision: str | None = None, label_map: Mapping | None = None,
                 device: str = "cpu", max_length: int = 256, stride: int = 64,
                 min_confidence: float = 0.0, local_files_only: bool = False,
                 cache_dir: str | Path | None = None, cpu_threads: int = 4):
        if public_demo and (model_path is not None or team_model is not None
                            or revision is not None or label_map is not None):
            raise ValueError("--public-demo fixes the model, revision and label map.")
        if team_model is not None and model_path is not None:
            raise ValueError("Choose either --team-model or --model.")
        if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1.")
        if not isinstance(max_length, int) or not 4 <= max_length <= 512:
            raise ValueError("max_length must be an integer between 4 and 512.")
        if not isinstance(stride, int) or not 0 <= stride < max_length - 2:
            raise ValueError("stride must satisfy 0 <= stride < max_length - 2.")
        if not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer.")
        manifest = read_manifest()
        source_kind = "user_supplied_checkpoint_training_provenance_unverified"
        training_data = "Not established from weights alone; confirm with the training owner."
        default_team = model_path is None and not public_demo
        candidate = None
        checkpoint_info = None
        if public_demo:
            demo = manifest["public_demo"]
            model_path, revision = demo["model_id"], demo["revision"]
            label_map, source_kind = demo["label_map"], demo["source_kind"]
            training_data = demo["training_dataset"]
        elif default_team:
            model_path, candidate = resolve_team_checkpoint(team_model, manifest=manifest)
        assert model_path is not None
        local_path = Path(model_path)
        is_local = local_path.is_dir()
        if not is_local and (isinstance(model_path, Path) or local_path.is_absolute()
                             or str(model_path).startswith((".", "~"))):
            raise CheckpointError(f"Checkpoint directory does not exist: {model_path}")
        if is_local:
            candidate = candidate or registered_candidate(local_path, manifest)
            checkpoint_info = inspect_checkpoint(
                local_path, expected_sha256=candidate.get("weights_sha256") if candidate else None,
                verify_hash=True)
            if checkpoint_info["status"] != "files_present_not_load_tested":
                raise CheckpointError(f"{checkpoint_info['status']}: " + "; ".join(checkpoint_info["issues"]))
            if candidate:
                hash_verified = checkpoint_info.get("expected_weight_hash_verified", False)
                source_kind = (candidate.get("source_kind", "team_repository_checkpoint") if hash_verified
                               else "team_checkpoint_path_identity_unverified")
                training_data = candidate["training_dataset"]
        try:
            import torch
            from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer
        except ImportError as exc:
            raise CheckpointError("Install NER_Integration/requirements.txt before loading a model.") from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use --device cpu.")
        if device == "cpu":
            torch.set_num_threads(cpu_threads)
        self.torch, self.device = torch, torch.device(device)
        self.max_length, self.stride, self.min_confidence = max_length, stride, min_confidence
        cache = Path(cache_dir) if cache_dir is not None else HERE / ".cache" / "huggingface"
        load_args = {"local_files_only": local_files_only or is_local, "trust_remote_code": False,
                     "cache_dir": str(cache), "revision": revision}
        try:
            config = AutoConfig.from_pretrained(str(model_path), **load_args)
            if config.model_type != "bert" or config.architectures != ["BertForTokenClassification"]:
                raise CheckpointError("Use a full BertForTokenClassification NER export, not a base LM or LoRA adapter.")
            if max_length > config.max_position_embeddings:
                raise ValueError("max_length exceeds the checkpoint position limit.")
            self.id2label = canonical_labels(label_map if label_map is not None else config.id2label,
                                            config.num_labels)
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True, **load_args)
            if not self.tokenizer.is_fast:
                raise CheckpointError("A fast tokenizer with original-text offsets is required.")
            if candidate and "do_lower_case" in candidate:
                normalizer = json.loads(self.tokenizer.backend_tokenizer.to_str()).get("normalizer", {})
                if normalizer.get("lowercase") != candidate["do_lower_case"]:
                    raise CheckpointError("Tokenizer casing does not match the registered training export.")
            if self.tokenizer.num_special_tokens_to_add(pair=False) != 2:
                raise CheckpointError("Expected the BERT [CLS] text [SEP] tokenizer layout.")
            model_args = dict(load_args)
            if public_demo:
                model_args["use_safetensors"] = True
            self.model, load_info = AutoModelForTokenClassification.from_pretrained(
                str(model_path), config=config, output_loading_info=True, **model_args)
            problems = {k: load_info.get(k) for k in
                        ("missing_keys", "mismatched_keys", "error_msgs") if load_info.get(k)}
            if problems:
                raise CheckpointError(f"Incomplete checkpoint; refusing newly initialized weights: {problems}")
            self.model.to(self.device).eval()
        except (CheckpointError, ValueError):
            raise
        except Exception as exc:
            raise CheckpointError(f"Unable to load trained NER checkpoint: {exc}") from exc
        self.metadata = {
            "model_id": candidate["name"] if candidate else (local_path.name if is_local else str(model_path)),
            "revision": revision or getattr(config, "_commit_hash", None),
            "source_kind": source_kind, "checkpoint_load_verified": True,
            "training_dataset": training_data,
            "id2label": self.id2label,
            "label_map_source": "explicit_override" if label_map is not None else "checkpoint_config",
            "missing_weight_keys": load_info.get("missing_keys", []),
            "unexpected_weight_keys": load_info.get("unexpected_keys", []),
            "device": str(self.device), "max_length": max_length, "stride": stride,
            "min_confidence": min_confidence, "cpu_threads": cpu_threads if device == "cpu" else None,
            "alignment": "fast_tokenizer_words_first_subword",
            "overlap_policy": "whole_word_windows_choose_most_central_context_first_on_ties",
            "confidence_method": "mean_predicted_label_softmax_over_entity_word_first_subwords",
            "confidence_calibrated": False,
            "tokenizer_do_lower_case": getattr(self.tokenizer, "do_lower_case", None),
            "versions": {name: version(name) for name in
                         ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub")},
        }
        if checkpoint_info:
            self.metadata["checkpoint_files"] = checkpoint_info["weight_files"]
            self.metadata["config_sha256"] = checkpoint_info["config_sha256"]
        if candidate:
            self.metadata.update(
                team_model_name=candidate["name"], metrics_file=candidate["metrics_file"],
                reported_validation_f1=candidate.get("validation_f1"),
                repository_revision=candidate.get("source_repository_revision", manifest["repository"]["revision"]),
                expected_weight_hash_verified=checkpoint_info.get("expected_weight_hash_verified", False),
                selection_rule=manifest["selection_rule"] if default_team else "explicit_model_selection",
                training_provenance=candidate.get("training_provenance", "repository_metadata_reported_not_retrained"))

    def _classify_encoding(self, enc, words: list[Word]) -> tuple[list[tuple[str, float]], int]:
        windows = word_windows(words, self.max_length - 2, self.stride)
        best: dict[int, tuple[int, str, float]] = {}
        for lo, hi in windows:
            first, last = words[lo].first_token, words[hi - 1].token_end
            ids = enc["input_ids"][first:last]
            batch = self.tokenizer.prepare_for_model(ids, add_special_tokens=True,
                                                     return_attention_mask=True,
                                                     return_token_type_ids=True,
                                                     return_tensors="pt", prepend_batch_axis=True,
                                                     verbose=False)
            if (batch["input_ids"].shape[1] != len(ids) + 2
                    or batch["input_ids"][0, 0].item() != self.tokenizer.cls_token_id
                    or batch["input_ids"][0, -1].item() != self.tokenizer.sep_token_id):
                raise CheckpointError("Unsupported special-token layout.")
            with self.torch.inference_mode():
                logits = self.model(**{k: v.to(self.device) for k, v in batch.items()}).logits[0]
                probabilities = logits.float().softmax(-1).cpu()
            for i in range(lo, hi):
                w = words[i]
                context = min(w.first_token - first, last - w.token_end)
                if i in best and best[i][0] >= context:
                    continue
                score, index = probabilities[w.first_token - first + 1].max(-1)
                best[i] = (context, self.id2label[index.item()], score.item())
        predictions = [(best[i][1], best[i][2]) for i in range(len(words))]
        return predictions, len(windows)

    def predict(self, text: str, sentence_id: str = "s001") -> dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError("text must be a string; it is never coerced or normalised.")
        if not isinstance(sentence_id, str) or not sentence_id:
            raise ValueError("sentence_id must be a nonempty string.")
        result = {"sentence_id": sentence_id, "text": text, "entities": [],
                  "window_count": 0, "warnings": []}
        if not text.strip():
            return result
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                             return_attention_mask=False, truncation=False, verbose=False)
        words = group_words(enc["offset_mapping"], enc.word_ids())
        predictions, window_count = self._classify_encoding(enc, words)
        entities, orphan_count = merge_bio(text, words, predictions, self.min_confidence)
        result.update(entities=entities, window_count=window_count)
        if window_count > 1:
            result["warnings"].append("Multiple overlapping windows; full text covered; context differs by window.")
        if orphan_count:
            result["warnings"].append(f"BIO repair: {orphan_count} orphan I-Disease tag(s) started a new mention.")
        return result

    def predict_tokens(self, tokens: list[str]) -> dict:
        """Use the dataset's word boundaries for BIO benchmark evaluation.

        These tags are aligned to supplied words. Use predict(text) for character
        offsets in original text; joining a TSV's tokens cannot recover original spacing.
        """
        if not isinstance(tokens, list) or any(not isinstance(t, str) or not t.strip() for t in tokens):
            raise TypeError("tokens must be a list of nonempty strings.")
        if not tokens:
            return {"tokens": [], "tags": [], "confidences": [], "window_count": 0}
        enc = self.tokenizer(tokens, is_split_into_words=True, add_special_tokens=False,
                             return_offsets_mapping=True, return_attention_mask=False,
                             truncation=False, verbose=False)
        words = group_words(enc["offset_mapping"], enc.word_ids())
        if len(words) != len(tokens):
            raise ValueError("Some supplied words produced no tokens; cannot align the benchmark labels.")
        predictions, count = self._classify_encoding(enc, words)
        return {"tokens": tokens[:], "tags": [p[0] for p in predictions],
                "confidences": [round(p[1], 8) for p in predictions], "window_count": count}

    def predict_many(self, sentences: list[str]) -> list[dict]:
        if not isinstance(sentences, list) or any(not isinstance(s, str) for s in sentences):
            raise TypeError("sentences must be a list of strings.")
        return [self.predict(s, f"s{i:03d}") for i, s in enumerate(sentences, 1)]

    def document(self, predictions: list[dict]) -> dict:
        return {"schema_version": "1.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "prediction_status": "executed", "model": self.metadata,
                "offset_convention": "zero_based_start_inclusive_end_exclusive_unicode_codepoints",
                "purpose": "qualitative_demo_not_a_benchmark", "predictions": predictions}


@lru_cache(maxsize=1)
def _default_recognizer() -> DiseaseNER:
    return DiseaseNER()


def extract_entities(sentence: str, *, recognizer: DiseaseNER | None = None) -> list[dict]:
    """Return disease mentions; pass a loaded recognizer for explicit model selection."""
    return (recognizer if recognizer is not None else _default_recognizer()).predict(sentence)["entities"]


def load_samples(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("sentences") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("Input JSON must be a list or an object containing a sentences list.")
    result, seen = [], set()
    for i, row in enumerate(rows, 1):
        row = {"text": row} if isinstance(row, str) else row
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError(f"Sample {i} has no string text.")
        sid = row.get("sentence_id", f"s{i:03d}")
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("Sample IDs must be nonempty, unique strings.")
        seen.add(sid)
        result.append({"sentence_id": sid, "text": row["text"]})
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--model", help="Full local NER checkpoint directory or a Hugging Face model ID")
    source.add_argument("--team-model", help="Registered team model name from model_manifest.json")
    source.add_argument("--public-demo", action="store_true", help="Explicit pinned public NCBI fallback")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--text", help="Original biomedical sentence (no normalisation)")
    inputs.add_argument("--input", type=Path, help="JSON sentences file; defaults to bundled 18 examples")
    p.add_argument("--output", type=Path, help="Write JSON here; otherwise print JSON to stdout")
    p.add_argument("--re-output", type=Path, help="Also write validated disease payloads for the RE owner")
    p.add_argument("--revision", help="Pin an explicitly supplied remote model revision")
    p.add_argument("--label-map", type=Path, help="Explicit JSON ID-to-BIO map when config lacks semantics")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--min-confidence", type=float, default=0.0)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--cache-dir", type=Path)
    args = p.parse_args(argv)
    try:
        samples = ([{"text": args.text, "sentence_id": "s001"}] if args.text is not None else
                   load_samples(args.input or HERE / "ner_test_sentences.json"))
        label_map = json.loads(args.label_map.read_text(encoding="utf-8")) if args.label_map else None
        ner = DiseaseNER(args.model, public_demo=args.public_demo, team_model=args.team_model,
                         revision=args.revision,
                         label_map=label_map, device=args.device, max_length=args.max_length,
                         stride=args.stride, min_confidence=args.min_confidence,
                         local_files_only=args.local_files_only, cache_dir=args.cache_dir,
                         cpu_threads=args.cpu_threads)
        predictions = [ner.predict(s["text"], s["sentence_id"]) for s in samples]
        if args.re_output:
            if __package__:
                from .re_interface import to_re_input, to_re_notebook_input
            else:
                from re_interface import to_re_input, to_re_notebook_input
            payload = {"schema_version": "1.0", "model": ner.metadata,
                       "sentences": [to_re_input(p) for p in predictions],
                       "relation_extraction_inputs": [to_re_notebook_input(p) for p in predictions],
                       "chemical_entities_supplied": False, "relation_model_executed": False}
            if args.output and args.output.resolve() == args.re_output.resolve():
                raise ValueError("--output and --re-output must be different files.")
        output = json.dumps(ner.document(predictions), ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(output, encoding="utf-8")
            temporary.replace(args.output)
        else:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8")
            print(output, end="")
        if args.re_output:
            args.re_output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.re_output.with_suffix(args.re_output.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(args.re_output)
        return 0
    except (CheckpointError, ValueError, TypeError, OSError) as exc:
        print(f"NER error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

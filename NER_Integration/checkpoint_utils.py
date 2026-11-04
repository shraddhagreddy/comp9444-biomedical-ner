"""Inspect local checkpoints without importing torch or executing training files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class CheckpointError(RuntimeError):
    """The checkpoint is absent, incomplete, or not a disease NER classifier."""


def read_manifest() -> dict:
    return json.loads((HERE / "model_manifest.json").read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lfs_pointer(path: Path) -> dict | None:
    if not path.is_file() or path.stat().st_size > 1024:
        return None
    content = path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    if not content.startswith("version https://git-lfs.github.com/spec/v1"):
        return None
    oid = re.search(r"^oid sha256:([0-9a-f]{64})$", content, re.MULTILINE)
    size = re.search(r"^size (\d+)$", content, re.MULTILINE)
    if oid is None or size is None:
        raise CheckpointError(f"Malformed Git LFS pointer: {path}")
    return {"sha256": oid.group(1), "size": int(size.group(1))}


def _inside(directory: Path, name: str) -> Path:
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise CheckpointError("Checkpoint index contains a path outside its directory.")
    return path


def inspect_checkpoint(path: str | Path, *, expected_sha256: str | None = None,
                       verify_hash: bool = False) -> dict:
    """A ready result means files are present, not that model inference was verified."""
    path = Path(path).resolve()
    report = {"directory": str(path), "status": "missing", "issues": [],
              "weight_files": [], "git_lfs_pointers": [], "checkpoint_load_verified": False}
    if not path.is_dir():
        report["issues"].append("Checkpoint directory does not exist.")
        return report
    report["status"] = "incomplete"
    try:
        config_path = path / "config.json"
        if not config_path.is_file():
            raise CheckpointError("Checkpoint has no config.json.")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        report["architecture"] = config.get("architectures")
        report["id2label"] = config.get("id2label")
        report["config_sha256"] = file_sha256(config_path)
        if not any((path / name).is_file() for name in ("tokenizer.json", "vocab.txt")):
            report["issues"].append("Checkpoint has no tokenizer.json or vocab.txt.")
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.txt"):
            if (path / name).is_file():
                pointer = lfs_pointer(path / name)
                if pointer:
                    report["git_lfs_pointers"].append({"file": name, **pointer})
        index = next((path / name for name in ("model.safetensors.index.json",
                     "pytorch_model.bin.index.json") if (path / name).is_file()), None)
        if index:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
            if not weight_map:
                raise CheckpointError("Checkpoint has an empty weight index.")
            names = sorted(set(weight_map.values()))
        else:
            names = [name for name in ("model.safetensors", "pytorch_model.bin")
                     if (path / name).is_file()][:1]
        if not names:
            report["issues"].append("Checkpoint has no model weights; metrics/tokenizer files are insufficient.")
        for name in names:
            weight = _inside(path, name)
            if not weight.is_file():
                report["issues"].append(f"Missing weight shard: {name}")
                continue
            pointer = lfs_pointer(weight)
            if pointer:
                report["git_lfs_pointers"].append({"file": name, **pointer})
                continue
            info = {"file": name, "bytes": weight.stat().st_size}
            if verify_hash or expected_sha256:
                info["sha256"] = file_sha256(weight)
            if weight.suffix == ".safetensors":
                with weight.open("rb") as stream:
                    first = stream.read(8)
                    length = struct.unpack("<Q", first)[0] if len(first) == 8 else 0
                    if not 1 <= length <= min(16 * 1024 * 1024, info["bytes"] - 8):
                        raise CheckpointError(f"Invalid safetensors header: {name}")
                    header = json.loads(stream.read(length))
                info["classifier_shapes"] = {k: v.get("shape") for k, v in header.items()
                                              if k.startswith("classifier.")}
            report["weight_files"].append(info)
        if report["git_lfs_pointers"]:
            report["status"] = "git_lfs_pointer"
            report["issues"].append("Git LFS pointers are not model weights. Download the full checkpoint first.")
        elif names and not report["issues"]:
            report["status"] = "files_present_not_load_tested"
        if expected_sha256 and report["status"] == "files_present_not_load_tested":
            if len(report["weight_files"]) != 1 or report["weight_files"][0]["sha256"] != expected_sha256:
                report["status"] = "hash_mismatch"
                report["issues"].append("Weights do not match the registered repository checkpoint SHA256.")
            else:
                report["expected_weight_hash_verified"] = True
    except (CheckpointError, OSError, ValueError, TypeError) as exc:
        report["status"] = "incomplete"
        report["issues"].append(str(exc))
    return report


def candidate_paths(candidate: dict, root: Path = ROOT) -> list[Path]:
    return [(root / directory).resolve() for directory in candidate["search_directories"]]


def team_candidates(manifest: dict | None = None) -> list[dict]:
    return (manifest if manifest is not None else read_manifest()).get("team_models", [])


def resolve_team_checkpoint(model_name: str | None = None, *, manifest: dict | None = None,
                            root: Path = ROOT) -> tuple[Path, dict]:
    candidates = team_candidates(manifest)
    if model_name:
        candidates = [c for c in candidates if c["name"] == model_name]
        if not candidates:
            raise CheckpointError(f"Unknown team model: {model_name}")
    candidates = sorted(candidates, key=lambda c: -(c.get("validation_f1") or -1))
    unavailable = []
    for candidate in candidates:
        for path in candidate_paths(candidate, root):
            info = inspect_checkpoint(path, expected_sha256=candidate.get("weights_sha256"))
            if info["status"] == "files_present_not_load_tested":
                return path, candidate
            unavailable.append(f"{candidate['name']}: {info['status']}")
    raise CheckpointError(
        "No complete team checkpoint is available. " + "; ".join(dict.fromkeys(unavailable)) +
        ". Run NER_Integration/prepare_team_checkpoint.py after obtaining repository access, "
        "or supply --model PATH to the complete exported model. Public examples require --public-demo."
    )


def registered_candidate(path: Path, manifest: dict | None = None) -> dict | None:
    resolved = path.resolve()
    for candidate in team_candidates(manifest):
        if resolved in candidate_paths(candidate):
            return candidate
    return None


def checkpoint_inventory(*, root: Path = ROOT, verify_hash: bool = False) -> dict:
    entries = []
    for candidate in team_candidates():
        for path in candidate_paths(candidate, root):
            info = inspect_checkpoint(path, verify_hash=verify_hash)
            info["directory"] = path.relative_to(root.resolve()).as_posix()
            entries.append({"name": candidate["name"], "reported_validation_f1": candidate.get("validation_f1"),
                            "training_dataset_reported": candidate.get("training_dataset"), **info})
    return {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Registered team disease NER exports; structural inspection only",
            "inference_executed": False, "checkpoints": entries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = (inspect_checkpoint(args.model, verify_hash=args.verify_hashes) if args.model
              else checkpoint_inventory(verify_hash=args.verify_hashes))
    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    else:
        print(content, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

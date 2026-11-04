"""Fetch one pinned team export with Git LFS, or import a complete local export.

Uses Git's existing authentication. It never asks for or prints an access token.
Original repository files are preserved; the export is installed under models/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .checkpoint_utils import (CheckpointError, HERE, inspect_checkpoint,
                                   read_manifest, team_candidates)
else:
    from checkpoint_utils import (CheckpointError, HERE, inspect_checkpoint,
                                  read_manifest, team_candidates)


def run_git(arguments: list[str], *, cwd: Path | None = None) -> None:
    env = os.environ.copy()
    env.update(GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    try:
        result = subprocess.run(["git", "-c", "credential.interactive=false", *arguments],
                                cwd=cwd, env=env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=600)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise CheckpointError("Git/Git LFS is missing or the download timed out.") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1800:]
        raise CheckpointError(
            "Cannot fetch the team checkpoint. Confirm the repository URL and sign in "
            "with an account that has access (for example, gh auth login and gh auth setup-git). "
            "A GitHub source ZIP normally contains LFS pointers, not full weights. " + detail)


def install_export(source: Path, destination: Path, candidate: dict) -> dict:
    expected = candidate.get("weights_sha256")
    info = inspect_checkpoint(source, expected_sha256=expected, verify_hash=True)
    if info["status"] != "files_present_not_load_tested":
        raise CheckpointError("Source export is incomplete: " + "; ".join(info["issues"]))
    if destination.exists():
        current = inspect_checkpoint(destination, expected_sha256=expected, verify_hash=True)
        if current["status"] == "files_present_not_load_tested" and current["weight_files"] == info["weight_files"]:
            return current
        raise CheckpointError("Destination already contains a different/incomplete export. Choose --destination PATH.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=destination.parent) as temp:
        staging = Path(temp).resolve()
        if not staging.is_relative_to(destination.parent.resolve()):
            raise CheckpointError("Staging directory is outside the intended model directory.")
        staged_model = staging / "model"
        staged_model.mkdir()
        # training_args.bin may contain pickle data; it is not needed for inference.
        for path in source.iterdir():
            if path.is_file() and path.name != "training_args.bin":
                shutil.copy2(path, staged_model / path.name)
        checked = inspect_checkpoint(staged_model, expected_sha256=expected, verify_hash=True)
        if checked["status"] != "files_present_not_load_tested":
            raise CheckpointError("Installed export failed integrity checks.")
        (staged_model / "integration_source.json").write_text(json.dumps({
            "team_model": candidate["name"], "weight_files": checked["weight_files"],
            "training_dataset_reported": candidate["training_dataset"],
            "checkpoint_load_verified": False}, indent=2) + "\n", encoding="utf-8")
        staged_model.rename(destination)
    return inspect_checkpoint(destination, expected_sha256=expected, verify_hash=True)


def prepare(candidate: dict, *, source: Path | None = None, destination: Path | None = None,
            repository_url: str | None = None, revision: str | None = None) -> dict:
    manifest = read_manifest()
    destination = (destination or HERE / "models" / candidate["name"]).resolve()
    if source:
        return install_export(source.resolve(), destination, candidate)
    repository_url = repository_url or manifest["repository"]["url"]
    revision = revision or manifest["repository"]["revision"]
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?", repository_url):
        raise CheckpointError("Use a GitHub HTTPS repository URL without embedded credentials.")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise CheckpointError("Pin the download to a full 40-character repository commit.")
    directory = candidate.get("repository_directory")
    if not directory:
        raise CheckpointError("This model has no repository export. Obtain the full checkpoint from its owner and use --source PATH.")
    relative = PurePosixPath(directory)
    if relative.is_absolute() or ".." in relative.parts:
        raise CheckpointError("Invalid checkpoint directory in manifest.")
    current = inspect_checkpoint(destination, expected_sha256=candidate.get("weights_sha256"))
    if current["status"] == "files_present_not_load_tested":
        return current
    cache = (HERE / ".cache" / "team-download").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    run_git(["lfs", "version"])
    print(f"Downloading {candidate['name']} at {revision}; only its export will be fetched.", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix="fetch-", dir=cache, ignore_cleanup_errors=True) as temp:
        checkout = Path(temp).resolve()
        if not checkout.is_relative_to(cache):
            raise CheckpointError("Download directory is outside the integration cache.")
        run_git(["init", "--quiet"], cwd=checkout)
        run_git(["remote", "add", "origin", repository_url], cwd=checkout)
        run_git(["lfs", "install", "--local", "--skip-smudge"], cwd=checkout)
        run_git(["sparse-checkout", "init", "--cone"], cwd=checkout)
        run_git(["sparse-checkout", "set", directory], cwd=checkout)
        run_git(["fetch", "--depth=1", "--filter=blob:none", "origin", revision], cwd=checkout)
        run_git(["checkout", "--detach", "FETCH_HEAD"], cwd=checkout)
        run_git(["lfs", "pull", "--include", f"{directory}/*", "--exclude", ""], cwd=checkout)
        return install_export(checkout / directory, destination, candidate)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-model", help="Defaults to highest-validation downloadable team export")
    parser.add_argument("--source", type=Path, help="Complete local checkpoint instead of a GitHub download")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--repository-url")
    parser.add_argument("--revision")
    parser.add_argument("--report", type=Path, default=HERE / "checkpoint_download_report.json")
    args = parser.parse_args(argv)
    candidates = team_candidates()
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "not_executed", "checkpoint_load_verified": False}
    try:
        available = ([c for c in candidates if c["name"] == args.team_model] if args.team_model
                     else [c for c in candidates if c.get("repository_directory")])
        if not available:
            raise CheckpointError("Unknown/unavailable team model. See model_manifest.json.")
        candidate = max(available, key=lambda c: c.get("validation_f1") or -1)
        report["team_model"] = candidate["name"]
        registered_repository = read_manifest()["repository"]
        report["repository"] = {
            "url": args.repository_url or registered_repository["url"],
            "revision": args.revision or registered_repository["revision"]}
        info = prepare(candidate, source=args.source, destination=args.destination,
                       repository_url=args.repository_url, revision=args.revision)
        report.update(status="files_ready_inference_not_yet_verified", checkpoint=info)
        print(f"Checkpoint files ready: {info['directory']}")
        code = 0
    except (CheckpointError, OSError, ValueError) as exc:
        report.update(status="blocked", error=str(exc))
        print(f"Checkpoint error: {exc}", file=sys.stderr)
        code = 2
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

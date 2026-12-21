"""Small, hash-bound runner for animal video-to-skeletal-animation cases.

This orchestrates declared stages; it does not make semantic animation decisions.
Existing assets may be imported as evidence without claiming this runner produced
them. Command stages are deliberately conservative about pre-existing outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECEIPT_NAME = "animal-workflow-run.json"
RUNNER_VERSION = 1
READY = {"ready"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(workspace: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Expected a workspace-relative path: {relative!r}")
    target = (workspace / relative).resolve()
    if not target.is_relative_to(workspace):
        raise ValueError(f"Path escapes workspace: {relative!r}")
    return target


def _hash_files(workspace: Path, names: list[str]) -> tuple[dict[str, str], list[str]]:
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for name in names:
        path = _path(workspace, name)
        if path.is_file():
            hashes[name] = _sha256(path)
        else:
            missing.append(name)
    return hashes, missing


def load_recipe(recipe_path: Path, workspace: Path) -> dict[str, Any]:
    workspace = workspace.resolve()
    recipe = json.loads(recipe_path.read_text())
    if recipe.get("version") != 1 or not isinstance(recipe.get("stages"), list):
        raise ValueError("Recipe requires version 1 and a stages array")
    _path(workspace, recipe.get("case_dir"))
    if not recipe["stages"]:
        raise ValueError("Recipe must declare stages")
    seen: set[str] = set()
    for stage in recipe["stages"]:
        sid, kind = stage.get("id"), stage.get("kind")
        if not isinstance(sid, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", sid) or sid in seen:
            raise ValueError(f"Invalid or repeated stage id: {sid!r}")
        if kind not in ("command", "external", "review"):
            raise ValueError(f"Invalid kind for {sid}: {kind!r}")
        dependencies = stage.get("depends_on", [])
        if not isinstance(dependencies, list) or any(dep not in seen for dep in dependencies):
            raise ValueError(f"Stage {sid} dependencies must refer to preceding stages")
        for key in ("inputs", "outputs"):
            names = stage.get(key, [])
            if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
                raise ValueError(f"Stage {sid} requires a {key} array of paths")
            for name in names:
                _path(workspace, name)
        if kind == "command":
            argv = stage.get("argv")
            if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv):
                raise ValueError(f"Command stage {sid} requires an argv array")
            if not stage.get("outputs"):
                raise ValueError(f"Command stage {sid} requires declared outputs")
            timeout = stage.get("timeout_seconds")
            if timeout is not None and (not isinstance(timeout, (int, float)) or timeout <= 0):
                raise ValueError(f"Command stage {sid} requires a positive timeout_seconds")
        if kind == "external" and not stage.get("outputs"):
            raise ValueError(f"External stage {sid} requires declared outputs")
        if kind == "review":
            if stage.get("outputs") or not isinstance(stage.get("subject"), str):
                raise ValueError(f"Review stage {sid} requires a subject and no outputs")
            _path(workspace, stage["subject"])
        seen.add(sid)
    return recipe


def _load_receipt(path: Path, recipe_path: Path) -> dict[str, Any]:
    receipt = json.loads(path.read_text()) if path.exists() else {}
    if receipt and receipt.get("version") != RUNNER_VERSION:
        raise ValueError(f"Unsupported receipt version in {path}")
    if receipt and receipt.get("recipe") != str(recipe_path.resolve()):
        raise ValueError(f"Receipt belongs to another recipe: {path}")
    if receipt and receipt.get("case_dir") != str(path.parent.resolve()):
        raise ValueError(f"Receipt belongs to another case directory: {path}")
    receipt.setdefault("version", RUNNER_VERSION)
    receipt.setdefault("recipe", str(recipe_path.resolve()))
    receipt.setdefault("stages", {})
    receipt.setdefault("reviews", [])
    return receipt


def _save_receipt(path: Path, receipt: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt["updated_at"] = _now()
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary, path)


def _stage_evidence(stage: dict[str, Any], workspace: Path, prior: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    names = list(stage.get("inputs", []))
    if stage["kind"] == "review":
        names.append(stage["subject"])
    input_hashes, missing = _hash_files(workspace, list(dict.fromkeys(names)))
    dependency_receipts = {
        dep: {key: prior[dep].get(key) for key in ("signature", "status", "origin", "output_hashes")}
        for dep in stage.get("depends_on", [])
    }
    evidence = {
        "runner_version": RUNNER_VERSION,
        "stage": stage,
        "input_hashes": input_hashes,
        "dependency_receipts": dependency_receipts,
    }
    return evidence, missing


def _command(stage: dict[str, Any], workspace: Path, log_path: Path) -> tuple[int, str | None]:
    argv = [sys.executable if arg == "@python" else arg for arg in stage["argv"]]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        try:
            completed = subprocess.run(argv, cwd=workspace, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=stage.get("timeout_seconds"), check=False)
            return completed.returncode, None
        except subprocess.TimeoutExpired:
            return 124, "timeout"
        except OSError as exc:
            return 127, f"{type(exc).__name__}: {exc}"


def run_recipe(recipe_path: Path, workspace: Path, *, dry_run: bool = False,
               execute_commands: bool = True) -> dict[str, Any]:
    """Refresh a case receipt; command execution requires missing outputs.

    An unchanged successful receipt is resumed. An edited input/output blocks a
    command instead of silently overwriting the candidate. External stages only
    import current files and never claim command provenance.
    """
    workspace = workspace.resolve()
    recipe = load_recipe(recipe_path, workspace)
    case_dir = _path(workspace, recipe["case_dir"])
    receipt_path = case_dir / RECEIPT_NAME
    receipt = _load_receipt(receipt_path, recipe_path)
    receipt["recipe_sha256"] = _sha256(recipe_path)
    receipt["case_dir"] = str(case_dir)
    prior: dict[str, dict[str, Any]] = {}
    for stage in recipe["stages"]:
        sid, kind = stage["id"], stage["kind"]
        previous = receipt["stages"].get(sid, {})
        deps_blocked = [dep for dep in stage.get("depends_on", []) if prior[dep]["status"] not in READY]
        evidence, missing_inputs = _stage_evidence(stage, workspace, prior)
        signature = _fingerprint(evidence)
        output_hashes, missing_outputs = _hash_files(workspace, stage.get("outputs", []))
        common = {"kind": kind, "signature": signature, "input_hashes": evidence["input_hashes"],
                  "output_hashes": output_hashes, "depends_on": stage.get("depends_on", [])}
        if deps_blocked or missing_inputs:
            current = {**common, "status": "blocked", "reason": "missing_dependencies_or_inputs",
                       "blocked_dependencies": deps_blocked, "missing_inputs": missing_inputs}
        elif kind == "review":
            subject_hash = evidence["input_hashes"][stage["subject"]]
            rejected = [r for r in receipt["reviews"] if r["stage"] == sid and
                        r["decision"] == "rejected" and r["subject_sha256"] == subject_hash]
            current_reviews = [r for r in receipt["reviews"] if r["stage"] == sid and
                               r["signature"] == signature]
            latest_review = current_reviews[-1] if current_reviews else None
            if rejected:
                current = {**common, "status": "rejected", "subject_sha256": subject_hash,
                           "reason": "persistent_rejection_of_this_asset", "review": rejected[-1]}
            elif latest_review and latest_review["decision"] == "accepted":
                current = {**common, "status": "ready", "origin": "reviewed", "subject_sha256": subject_hash,
                           "review": latest_review}
            elif latest_review:
                current = {**common, "status": "needs_review", "subject_sha256": subject_hash,
                           "reason": "latest_review_needs_work", "review": latest_review}
            else:
                current = {**common, "status": "needs_review", "subject_sha256": subject_hash,
                           "reason": "no_current_review"}
        elif kind == "external":
            current = {**common, "status": "blocked" if missing_outputs else "ready",
                       "origin": "imported", "missing_outputs": missing_outputs,
                       "reason": "missing_existing_artifacts" if missing_outputs else "existing_artifacts_hash_bound_no_execution_claim"}
        elif (previous.get("status") == "ready" and previous.get("origin") == "executed"
              and previous.get("signature") == signature and previous.get("output_hashes") == output_hashes
              and not missing_outputs):
            current = {**common, "status": "ready", "origin": "executed", "resumed": True,
                       "log": previous.get("log"), "completed_at": previous.get("completed_at")}
        elif output_hashes:
            current = {**common, "status": "blocked", "reason": "untracked_or_stale_outputs",
                       "missing_outputs": missing_outputs}
        elif dry_run or not execute_commands:
            current = {**common, "status": "would_run", "reason": "command_not_executed"}
        else:
            log_path = case_dir / "animal-workflow-logs" / f"{sid}.log"
            code, error = _command(stage, workspace, log_path)
            output_hashes, missing_outputs = _hash_files(workspace, stage["outputs"])
            current = {**common, "output_hashes": output_hashes, "origin": "executed",
                       "status": "ready" if code == 0 and not missing_outputs else "failed",
                       "exit_code": code, "log": str(log_path), "completed_at": _now()}
            if error:
                current["error"] = error
            if missing_outputs:
                current["missing_outputs"] = missing_outputs
        prior[sid] = current
        receipt["stages"][sid] = current
        if not dry_run:
            _save_receipt(receipt_path, receipt)
    receipt["summary"] = {
        "ready": [sid for sid, result in prior.items() if result["status"] == "ready"],
        "needs_review": [sid for sid, result in prior.items() if result["status"] == "needs_review"],
        "rejected": [sid for sid, result in prior.items() if result["status"] == "rejected"],
        "blocked_or_failed": [sid for sid, result in prior.items() if result["status"] in ("blocked", "failed", "would_run")],
        "meaning": "Ready is only a stage/receipt status; it does not qualify animation quality or user acceptance.",
    }
    if not dry_run:
        _save_receipt(receipt_path, receipt)
    return receipt


def record_review(recipe_path: Path, workspace: Path, stage_id: str, decision: str,
                  reviewer: str, reason: str) -> dict[str, Any]:
    if decision not in ("accepted", "rejected", "needs_review") or not reviewer.strip() or not reason.strip():
        raise ValueError("Review requires a decision, reviewer, and concrete reason")
    workspace = workspace.resolve()
    recipe = load_recipe(recipe_path, workspace)
    stage = next((item for item in recipe["stages"] if item["id"] == stage_id), None)
    if not stage or stage["kind"] != "review":
        raise ValueError(f"Unknown review stage: {stage_id}")
    case_dir = _path(workspace, recipe["case_dir"])
    receipt_path = case_dir / RECEIPT_NAME
    if not receipt_path.exists():
        raise ValueError("Run the recipe before recording a review")
    receipt = _load_receipt(receipt_path, recipe_path)
    # No command execution here; stale dependencies remain blocked.
    current = run_recipe(recipe_path, workspace, dry_run=True, execute_commands=False)
    result = current["stages"][stage_id]
    if result["status"] not in ("needs_review", "ready", "rejected"):
        raise ValueError(f"Review evidence is unavailable or stale: {result['status']}")
    record = {"stage": stage_id, "decision": decision, "reviewer": reviewer.strip(),
              "reason": reason.strip(), "signature": result["signature"],
              "subject_sha256": result["subject_sha256"], "input_hashes": result["input_hashes"],
              "recorded_at": _now()}
    receipt["reviews"].append(record)
    _save_receipt(receipt_path, receipt)
    run_recipe(recipe_path, workspace, execute_commands=False)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("run", help="Execute missing command stages and refresh receipts")
    sub.add_parser("status", help="Inspect the current recipe without executing or writing")
    review = sub.add_parser("review", help="Record a hash-bound human/agent review")
    review.add_argument("stage")
    review.add_argument("decision", choices=("accepted", "rejected", "needs_review"))
    review.add_argument("--reviewer", required=True)
    review.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "review":
            record_review(args.recipe, args.workspace, args.stage, args.decision, args.reviewer, args.reason)
            receipt = run_recipe(args.recipe, args.workspace, dry_run=True, execute_commands=False)
        else:
            receipt = run_recipe(args.recipe, args.workspace, dry_run=args.action == "status")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"animal-runner: {exc}\n")
    for sid, result in receipt["stages"].items():
        print(f"{sid:24} {result['status']:14} {result.get('origin', '')} {result.get('reason', '')}")
    print(f"receipt: {_path(args.workspace.resolve(), load_recipe(args.recipe, args.workspace.resolve())['case_dir']) / RECEIPT_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

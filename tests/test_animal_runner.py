import json
import sys
from pathlib import Path

import pytest

from animagic.animal_runner import RECEIPT_NAME, load_recipe, record_review, run_recipe


def recipe(tmp_path: Path, stages: list[dict]) -> Path:
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps({"version": 1, "case_dir": "case", "stages": stages}))
    return path


def test_command_resumes_only_on_identical_inputs_and_outputs(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("first")
    script = tmp_path / "copy.py"
    script.write_text("from pathlib import Path\nPath('case/result.txt').write_text(Path('input.txt').read_text())\n")
    config = recipe(tmp_path, [
        {"id": "copy", "kind": "command", "inputs": ["input.txt", "copy.py"],
         "outputs": ["case/result.txt"], "argv": ["@python", "copy.py"]},
        {"id": "visual_review", "kind": "review", "depends_on": ["copy"],
         "inputs": ["input.txt"], "subject": "case/result.txt"},
    ])
    first = run_recipe(config, tmp_path)
    assert first["stages"]["copy"]["status"] == "ready"
    assert first["stages"]["copy"]["origin"] == "executed"
    assert first["stages"]["visual_review"]["status"] == "needs_review"
    original_log = first["stages"]["copy"]["log"]
    second = run_recipe(config, tmp_path)
    assert second["stages"]["copy"]["resumed"] is True
    assert second["stages"]["copy"]["log"] == original_log
    assert (tmp_path / "case/result.txt").read_text() == "first"
    source.write_text("changed")
    stale = run_recipe(config, tmp_path)
    assert stale["stages"]["copy"]["status"] == "blocked"
    assert stale["stages"]["copy"]["reason"] == "untracked_or_stale_outputs"
    assert stale["stages"]["visual_review"]["status"] == "blocked"
    assert (tmp_path / "case/result.txt").read_text() == "first"


def test_existing_stage_is_imported_and_rejection_persists_for_same_asset(tmp_path):
    (tmp_path / "case").mkdir()
    asset = tmp_path / "case/asset.glb"
    audit = tmp_path / "case/audit.json"
    asset.write_bytes(b"candidate A")
    audit.write_text("old audit")
    config = recipe(tmp_path, [
        {"id": "import_asset", "kind": "external", "outputs": ["case/asset.glb", "case/audit.json"]},
        {"id": "contact_review", "kind": "review", "depends_on": ["import_asset"],
         "inputs": ["case/audit.json"], "subject": "case/asset.glb"},
    ])
    initial = run_recipe(config, tmp_path)
    assert initial["stages"]["import_asset"]["origin"] == "imported"
    record_review(config, tmp_path, "contact_review", "rejected", "test reviewer", "Visible foot penetration")
    rejected = json.loads((tmp_path / "case" / RECEIPT_NAME).read_text())
    assert rejected["stages"]["contact_review"]["status"] == "rejected"
    audit.write_text("updated audit")
    record_review(config, tmp_path, "contact_review", "accepted", "test reviewer", "New measurement")
    still_rejected = run_recipe(config, tmp_path)
    assert still_rejected["stages"]["contact_review"]["status"] == "rejected"
    asset.write_bytes(b"candidate B")
    changed_asset = run_recipe(config, tmp_path)
    assert changed_asset["stages"]["contact_review"]["status"] == "needs_review"


def test_review_is_hash_bound_to_current_evidence(tmp_path):
    (tmp_path / "case").mkdir()
    (tmp_path / "case/asset.glb").write_bytes(b"candidate")
    (tmp_path / "case/audit.json").write_text("v1")
    config = recipe(tmp_path, [
        {"id": "asset", "kind": "external", "outputs": ["case/asset.glb"]},
        {"id": "quality", "kind": "review", "depends_on": ["asset"],
         "inputs": ["case/audit.json"], "subject": "case/asset.glb"},
    ])
    run_recipe(config, tmp_path)
    record_review(config, tmp_path, "quality", "accepted", "test reviewer", "Inspected source and mesh")
    assert run_recipe(config, tmp_path)["stages"]["quality"]["status"] == "ready"
    record_review(config, tmp_path, "quality", "needs_review", "test reviewer", "Need another angle")
    assert run_recipe(config, tmp_path)["stages"]["quality"]["status"] == "needs_review"
    (tmp_path / "case/audit.json").write_text("v2")
    assert run_recipe(config, tmp_path)["stages"]["quality"]["status"] == "needs_review"


def test_upstream_protocol_change_invalidates_downstream_review_with_same_asset(tmp_path):
    (tmp_path / "case").mkdir()
    (tmp_path / "case/asset.glb").write_bytes(b"same candidate")
    protocol = tmp_path / "case/protocol.json"
    protocol.write_text("v1")
    config = recipe(tmp_path, [
        {"id": "recovery", "kind": "external", "inputs": ["case/protocol.json"],
         "outputs": ["case/asset.glb"]},
        {"id": "review", "kind": "review", "depends_on": ["recovery"],
         "subject": "case/asset.glb"},
    ])
    run_recipe(config, tmp_path)
    record_review(config, tmp_path, "review", "accepted", "test reviewer", "Current protocol checked")
    assert run_recipe(config, tmp_path)["stages"]["review"]["status"] == "ready"
    protocol.write_text("v2")
    changed = run_recipe(config, tmp_path)
    assert changed["stages"]["recovery"]["output_hashes"]["case/asset.glb"]
    assert changed["stages"]["review"]["status"] == "needs_review"


def test_runner_refuses_path_escape_and_preexisting_untracked_command_output(tmp_path):
    (tmp_path / "case").mkdir()
    (tmp_path / "case/result.txt").write_text("saved")
    config = recipe(tmp_path, [
        {"id": "copy", "kind": "command", "outputs": ["case/result.txt"],
         "argv": [sys.executable, "-c", "print('should not run')"]}
    ])
    report = run_recipe(config, tmp_path)
    assert report["stages"]["copy"]["reason"] == "untracked_or_stale_outputs"
    assert (tmp_path / "case/result.txt").read_text() == "saved"
    bad = recipe(tmp_path, [
        {"id": "escape", "kind": "external", "outputs": ["../outside"]}
    ])
    with pytest.raises(ValueError, match="workspace-relative"):
        load_recipe(bad, tmp_path)


def test_receipt_cannot_be_reused_by_a_second_recipe_for_same_case(tmp_path):
    (tmp_path / "case").mkdir()
    (tmp_path / "case/asset.glb").write_bytes(b"asset")
    first = recipe(tmp_path, [{"id": "asset", "kind": "external", "outputs": ["case/asset.glb"]}])
    run_recipe(first, tmp_path)
    second = tmp_path / "second.json"
    second.write_text(first.read_text())
    with pytest.raises(ValueError, match="another recipe"):
        run_recipe(second, tmp_path)

"""End-to-end run on a synthetic creature with mock GPU stages and a mock video provider."""
from __future__ import annotations

import time
from pathlib import Path

from .blender_runner import run_script
from .config import Settings
from .pipeline import log, prepare_character, run_concept

TEST_ASSET = Path("assets") / "test_creature.glb"
CONCEPTS = [
    ("the creature trots forward and looks around", "skeletal"),
    ("the creature squashes and stretches like jelly", "vertex_cache"),
]


def run(settings: Settings, *, preview: bool = False) -> dict:
    settings = settings.model_copy(update={"backend": "mock", "video_provider": "mock",
                                           "runs_dir": Path(settings.runs_dir) / "_selftest",
                                           "preview": preview, "clip_seconds": 4})
    t0 = time.time()
    TEST_ASSET.parent.mkdir(parents=True, exist_ok=True)
    if not TEST_ASSET.exists():
        log("building synthetic test creature")
        run_script(settings, "make_test_character", out=str(TEST_ASSET))
    prepare_character(settings, "selftest-creature", TEST_ASSET, force=True)
    results = []
    ok = True
    for concept, expected in CONCEPTS:
        s = run_concept(settings, "selftest-creature", concept, force=True)
        passed = s["mode"] == expected and all(Path(v).exists() for k, v in s["candidate_export"].items() if k != "topology")
        passed &= (s["status"] == "needs_review" and not s["export"] and
                   Path(s["quality"]["report"]).exists())  # mock clips have no declared playback contract
        ok &= passed
        results.append({"concept": concept, "expected": expected, "got": s["mode"], "route_mean": round(s["route"]["mean"], 5),
                        "fit_residual": s.get("fit_residual_mean"), "frames": s["frames"], "passed": passed,
                        "export": s["export"]})
    return {"ok": ok, "seconds": round(time.time() - t0, 1), "results": results}

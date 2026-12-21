"""Run directories and the per-concept manifest used for resumable stages."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .config import Settings


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "concept"


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {"stages": {}, "meta": {}}
        if path.exists():
            self.data = json.loads(path.read_text())

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, default=str))

    def get(self, stage: str) -> dict | None:
        s = self.data["stages"].get(stage)
        return s["outputs"] if s and s.get("status") == "done" else None

    def start(self, stage: str) -> None:
        self.data["stages"][stage] = {"status": "running", "started": time.time()}
        self.save()

    def done(self, stage: str, outputs: dict) -> dict:
        s = self.data["stages"].setdefault(stage, {})
        s.update({"status": "done", "finished": time.time(), "outputs": outputs})
        self.save()
        return outputs

    def fail(self, stage: str, error: str) -> None:
        s = self.data["stages"].setdefault(stage, {})
        s.update({"status": "failed", "finished": time.time(), "error": error})
        self.save()

    def meta(self, **kv) -> None:
        self.data["meta"].update(kv)
        self.save()


class Workspace:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = Path(settings.runs_dir)

    def char_dir(self, name: str) -> Path:
        return self.root / slugify(name)

    def rig_dir(self, name: str) -> Path:
        return self.char_dir(name) / "rig"

    def char_manifest(self, name: str) -> Manifest:
        return Manifest(self.char_dir(name) / "character.json")

    def concept_dir(self, name: str, slug: str) -> Path:
        return self.char_dir(name) / "concepts" / slug

    def concept_manifest(self, name: str, slug: str) -> Manifest:
        return Manifest(self.concept_dir(name, slug) / "manifest.json")

    def list_characters(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / "character.json").exists())

"""Run identity and provenance for the M0 benchmark.

Every run gets a directory and a manifest. The manifest is the only thing a reader should need to know what was
run, with which inputs, and whether it was synthetic. It intentionally records hashes, not just names.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
RUNS = BENCH / "runs"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def package_version() -> str:
    try:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("version = "):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return "unknown"


def run_id(prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}"


@dataclass
class Manifest:
    run_id: str
    case_id: str
    profile: str
    status: str
    dry_run: bool
    synthetic: bool
    created_at: str = field(default_factory=utc_now)
    git_sha: str | None = field(default_factory=git_sha)
    package_version: str = field(default_factory=package_version)
    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)
    criteria_version: str | None = None
    criteria_sha256: str | None = None
    case_sha256: str | None = None
    workflow_sha256: dict[str, str | None] = field(default_factory=dict)
    model: str | None = None
    inputs: dict = field(default_factory=dict)
    outputs: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    criteria: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "case_id": self.case_id,
            "profile": self.profile,
            "status": self.status,
            "dry_run": self.dry_run,
            "synthetic": self.synthetic,
            "created_at": self.created_at,
            "git_sha": self.git_sha,
            "package_version": self.package_version,
            "python": self.python,
            "platform": self.platform,
            "criteria_version": self.criteria_version,
            "criteria_sha256": self.criteria_sha256,
            "case_sha256": self.case_sha256,
            "workflow_sha256": self.workflow_sha256,
            "model": self.model,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "metrics": self.metrics,
            "criteria": self.criteria,
            "notes": self.notes,
        }

    def write(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "manifest.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path


def new_run_dir(prefix: str = "run") -> Path:
    path = RUNS / run_id(prefix)
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_manifest(directory: str | Path) -> dict:
    return json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8"))

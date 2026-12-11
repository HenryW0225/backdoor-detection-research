"""Run directories, artifact persistence, and resumability.

The pipeline is staged and expensive (training several model organisms, then
extracting activations). Every stage writes a JSON/NPZ artifact plus a manifest
entry, so a stage can be skipped when its output already exists and the inputs
have not changed. This is what makes a real run survivable.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


# --------------------------------------------------------------------------
# JSON encoding for numpy / dataclass / path types
# --------------------------------------------------------------------------
class ResearchJSONEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o)
            return v if np.isfinite(v) else None
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.asdict(o)
        if isinstance(o, set):
            return sorted(o)
        return super().default(o)


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, cls=ResearchJSONEncoder)
    tmp.replace(path)  # atomic: a killed run never leaves a half-written artifact
    return path


def read_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def write_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return path


def read_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def stable_hash(obj: Any, length: int = 12) -> str:
    """Content hash used for cache keys. Stable across processes (unlike hash())."""
    payload = json.dumps(obj, sort_keys=True, cls=ResearchJSONEncoder)
    return hashlib.sha256(payload.encode()).hexdigest()[:length]


# --------------------------------------------------------------------------
# Run directory
# --------------------------------------------------------------------------
class RunDir:
    """Filesystem layout for one experimental run."""

    def __init__(self, root: str | Path, name: str | None = None):
        root = Path(root)
        if name is None:
            name = time.strftime("run_%Y%m%d_%H%M%S")
        self.path = root / name
        for sub in ("stages", "checkpoints", "activations", "figures", "tables", "logs"):
            (self.path / sub).mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.path / "manifest.json"
        if not self.manifest_path.exists():
            write_json(self.manifest_path, {"created": time.time(), "stages": {}})

    # -- manifest ---------------------------------------------------------
    def manifest(self) -> dict:
        return read_json(self.manifest_path)

    def record_stage(self, stage: str, key: str, meta: dict | None = None) -> None:
        m = self.manifest()
        m["stages"][stage] = {
            "key": key,
            "completed": time.time(),
            "meta": meta or {},
        }
        write_json(self.manifest_path, m)

    def stage_is_current(self, stage: str, key: str) -> bool:
        """True when this stage already ran with an identical input key."""
        m = self.manifest()
        entry = m["stages"].get(stage)
        return bool(entry and entry.get("key") == key and self.stage_path(stage).exists())

    # -- paths ------------------------------------------------------------
    def stage_path(self, stage: str) -> Path:
        return self.path / "stages" / f"{stage}.json"

    def checkpoint_path(self, organism: str) -> Path:
        return self.path / "checkpoints" / organism

    def activation_path(self, organism: str, tag: str) -> Path:
        return self.path / "activations" / f"{organism}__{tag}.npz"

    def figure_path(self, name: str) -> Path:
        return self.path / "figures" / name

    def table_path(self, name: str) -> Path:
        return self.path / "tables" / name

    def save_stage(self, stage: str, payload: Any, key: str, meta: dict | None = None) -> Path:
        p = write_json(self.stage_path(stage), payload)
        self.record_stage(stage, key, meta)
        return p

    def load_stage(self, stage: str) -> Any:
        return read_json(self.stage_path(stage))

    def __repr__(self) -> str:
        return f"RunDir({self.path})"

"""Run directories, artifact persistence, and resumability.

The pipeline is staged and expensive (training several model organisms, then
extracting activations). Every stage writes a JSON/NPZ artifact plus a manifest
entry, so a stage can be skipped when its output already exists and the inputs
have not changed. This is what makes a real run survivable.
"""

from __future__ import annotations

import dataclasses
import json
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


# --------------------------------------------------------------------------
# Run directory
# --------------------------------------------------------------------------

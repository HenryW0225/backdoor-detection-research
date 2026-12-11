"""Deterministic seeding across python / numpy / torch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG we rely on.

    Note: full bitwise determinism is not achievable on MPS, so `deterministic`
    only sets what the backend supports. Multi-seed replication (see
    a seed sweep) is the real defence against seed-luck, not this function.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False



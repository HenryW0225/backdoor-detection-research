"""Console logging that stays readable during long multi-stage runs.

Also silences the HuggingFace weight-loading progress bars, which otherwise
emit tens of thousands of characters per model load and drown real output.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager

_CONFIGURED = False


def quiet_hf() -> None:
    """Suppress HF progress bars / advisory warnings. Call before importing usage."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:  # noqa: BLE001 - transformers may not be importable yet
        pass
    try:
        import datasets

        datasets.disable_progress_bars()
    except Exception:  # noqa: BLE001
        pass
    # httpx logs one INFO line per hub request; a model load emits a dozen.
    for noisy in ("httpx", "httpcore", "urllib3", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def setup_logging(level: int = logging.INFO, logfile: str | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    quiet_hf()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if logfile:
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str):
    """Log wall-clock duration of a block."""
    t0 = time.time()
    logger.info("%s ...", label)
    try:
        yield
    finally:
        logger.info("%s done in %.1fs", label, time.time() - t0)


def banner(logger: logging.Logger, text: str) -> None:
    logger.info("=" * 74)
    logger.info(text)
    logger.info("=" * 74)

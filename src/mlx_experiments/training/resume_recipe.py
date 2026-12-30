"""What a resume compares beyond the exact identity: EMA settings (refused) and kernel choices (warned about)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Switches outside the training config that change how a step is computed.
KERNEL_ENV = (
    "MFLUX_EXPERIMENTAL_KERNELS",
    "MFLUX_LORA_FOLD_COPY",
    "MFLUX_LORA_FOLD_REUSE",
    "MFLUX_LORA_FOLD_WIDE",
    "MFLUX_LORA_MERGE",
    "MFLUX_MOSS_PACKED_PROJECTIONS",
    "MFLUX_MOSS_TOKEN_BUCKETS",
)


def ema_difference(saved: dict[str, Any] | None, current: dict[str, Any] | None) -> str | None:
    """Name the EMA settings that differ, or None. A setting the checkpoint never recorded is not compared."""
    if not saved or not current:
        return None
    changed = [key for key in current if saved.get(key) is not None and float(saved[key]) != float(current[key])]
    return ", ".join(f"{key}: checkpoint {saved[key]}, now {current[key]}" for key in changed) or None


def kernel_recipe(**settings: Any) -> dict[str, Any]:
    return {**settings, **{key: os.environ.get(key) or None for key in KERNEL_ENV}}


def warn_on_change(what: str, saved: dict[str, Any] | None, current: dict[str, Any], checkpoint: Path) -> list[str]:
    """Warn, and return the differing names. A checkpoint that records none of this is not compared."""
    if not saved:
        return []
    changed = [key for key in current if key in saved and saved[key] != current[key]]
    if changed:
        logger.warning(
            "Resuming %s with different %s than the session that saved it (%s). Training continues.",
            checkpoint, what, "; ".join(f"{key}: then {saved[key]!r}, now {current[key]!r}" for key in changed),
        )
    return changed

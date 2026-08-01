"""Shared utility functions."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np


def configure_logging(level: str = "INFO") -> None:
    """Configure concise, timestamped application logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int) -> None:
    """Seed Python and NumPy for reproducible analysis."""
    random.seed(seed)
    np.random.seed(seed)


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder supporting common NumPy and pandas scalar values."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        return super().default(obj)


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    """Write a stable, human-readable JSON artifact."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, cls=NumpyJSONEncoder) + "\n",
        encoding="utf-8",
    )

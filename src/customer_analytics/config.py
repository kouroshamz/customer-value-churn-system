"""Typed configuration loading and path resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    """Configuration wrapper with convenient nested access."""

    values: dict[str, Any]
    root: Path

    def section(self, name: str) -> dict[str, Any]:
        """Return one required top-level configuration section."""
        value = self.values.get(name)
        if not isinstance(value, dict):
            raise KeyError(f"Missing configuration section: {name}")
        return value

    def path(self, section: str, key: str) -> Path:
        """Resolve a configured path relative to the repository root."""
        return (self.root / self.section(section)[key]).resolve()


def load_config(path: str | Path = "configs/base.yaml") -> ProjectConfig:
    """Load YAML configuration and infer the repository root."""
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    root = config_path.parent.parent
    return ProjectConfig(values=values, root=root)

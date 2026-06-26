"""Load a YAML file into a dataclass instance (keys only; extras ignored)."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Type, TypeVar

import yaml

T = TypeVar("T")


def load_dataclass_yaml(path: Path | str, cls: Type[T]) -> T:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError(f"YAML root must be a mapping, got {type(raw).__name__}")
    names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in raw.items() if k in names}
    return cls(**kwargs)

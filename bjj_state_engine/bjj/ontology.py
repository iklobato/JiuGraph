from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import json
import numpy as np

__all__ = [
    "VERSION",
    "ENUMS",
    "idx",
    "one_hot",
    "multi_hot",
    "EnumIndexer",
]

VERSION: str = "1.0.0"


@dataclass(frozen=True)
class EnumIndexer:
    """Lightweight helper to map string labels to indices and back for a single enum.

    Provides vector encoders as one-hot and multi-hot.
    """

    name: str
    labels: Sequence[str]

    def __post_init__(self) -> None:  # type: ignore[override]
        object.__setattr__(self, "label_to_index", {l: i for i, l in enumerate(self.labels)})
        object.__setattr__(self, "index_to_label", {i: l for i, l in enumerate(self.labels)})

    def to_index(self, value: str) -> int:
        if value not in self.label_to_index:
            raise KeyError(f"Unknown value '{value}' for enum {self.name}")
        return self.label_to_index[value]

    def to_one_hot(self, value: str) -> np.ndarray:
        vec = np.zeros(len(self.labels), dtype=np.float32)
        vec[self.to_index(value)] = 1.0
        return vec

    def to_multi_hot(self, values: Iterable[str]) -> np.ndarray:
        vec = np.zeros(len(self.labels), dtype=np.float32)
        for v in values:
            idx = self.to_index(v)
            vec[idx] = 1.0
        return vec


# Load enums once
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_ENUMS_PATH = _REPO_ROOT / "data" / "ontology" / "enums.json"
with _ENUMS_PATH.open("r", encoding="utf-8") as f:
    _raw_enums: Mapping[str, List[str]] = json.load(f)

ENUMS: Dict[str, EnumIndexer] = {
    name: EnumIndexer(name=name, labels=values) for name, values in _raw_enums.items()
}


def idx(enum_name: str, value: str) -> int:
    """Return index of a value in an enum.

    Raises KeyError if not present.
    """
    return ENUMS[enum_name].to_index(value)


def one_hot(enum_name: str, value: str) -> np.ndarray:
    """Return one-hot encoding for value in enum."""
    return ENUMS[enum_name].to_one_hot(value)


def multi_hot(enum_name: str, values: Iterable[str]) -> np.ndarray:
    """Return multi-hot encoding for list of values in enum."""
    return ENUMS[enum_name].to_multi_hot(values)

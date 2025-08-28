from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from torch.utils.data import Dataset

from bjj.features.encode import encode_node


class NodeEdgeJsonlDataset(Dataset):
    """Simple dataset that reads node JSONL and provides per-node features and labels.

    Targets for now:
      - macro_position (multiclass)
    Extensible later with next-actor and actions using edges.
    """

    def __init__(self, nodes_jsonl: str | Path) -> None:
        self.nodes_path = Path(nodes_jsonl)
        self._nodes: List[Dict] = [json.loads(l) for l in self.nodes_path.read_text().strip().splitlines()]

    def __len__(self) -> int:
        return len(self._nodes)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        node = self._nodes[idx]
        enc = encode_node(node)
        return enc

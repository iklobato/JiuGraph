from __future__ import annotations

import json
from pathlib import Path

from bjj.datasets.synthetic import make_synthetic


def _load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().strip().splitlines()]


def test_synth_generation(tmp_path: Path):
    root = tmp_path
    nodes_path, edges_path = make_synthetic(root, n_sequences=5, seed=7)

    assert nodes_path.exists() and edges_path.exists()

    nodes = _load_jsonl(nodes_path)
    edges = _load_jsonl(edges_path)

    # connected: each edge points to an existing node id
    node_ids = {n["node_id"] for n in nodes}
    for e in edges:
        assert e["from_node"] in node_ids
        assert e["to_node"] in node_ids

    # constraint: if TWO_ON_ONE present, B.RA blocked
    for n in nodes:
        if "TWO_ON_ONE" in n["interlocks_used"]:
            assert n["fighters"]["B"]["members_blocked"]["RA"] is True

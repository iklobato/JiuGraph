from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bjj.features.encode import MEMBER_ORDER, TOTAL_ACTIONS, FEATURE_DIM, encode_node, collate_batch

FIXT = Path(__file__).parent / "fixtures"


def test_encode_shapes():
    node = json.loads((FIXT / "sample_node.json").read_text())
    enc = encode_node(node)
    assert enc["members_features"].shape == (12, FEATURE_DIM)
    assert enc["legal_action_mask"].shape == (12, TOTAL_ACTIONS)
    assert enc["blocked_mask"].shape == (12,)
    assert enc["interlocks"].ndim == 1 and enc["interlocks"].shape[0] > 0
    assert enc["macro_position"].ndim == 1 and enc["macro_position"].shape[0] > 0


def test_blocked_mask_excludes_actions():
    node = json.loads((FIXT / "sample_node.json").read_text())
    # block A.RA explicitly
    node["fighters"]["A"]["members_blocked"]["RA"] = True
    enc = encode_node(node)
    # A.RA is index 0
    assert enc["blocked_mask"][0] == 1.0
    assert enc["legal_action_mask"][0].sum() == 0.0


def test_collate_batch():
    node = json.loads((FIXT / "sample_node.json").read_text())
    batch = [encode_node(node), encode_node(node)]
    collated = collate_batch(batch)
    assert collated["members_features"].shape[0] == 2

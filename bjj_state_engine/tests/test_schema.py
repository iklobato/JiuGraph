from __future__ import annotations

import json
from pathlib import Path

import pytest

from bjj.schema import Node, Edge

FIXT = Path(__file__).parent / "fixtures"


def test_node_validates():
    node_data = json.loads((FIXT / "sample_node.json").read_text())
    node = Node(**node_data)
    assert node.node_id == "n0"


def test_edge_validates():
    edge_data = json.loads((FIXT / "sample_edge.json").read_text())
    edge = Edge(**edge_data)
    assert edge.actor == "A"


def test_bad_enum_rejected():
    node_data = json.loads((FIXT / "sample_node.json").read_text())
    node_data["fighters"]["A"]["whole_state"]["torso_posture"] = "NOT_A_REAL"
    with pytest.raises(Exception):
        Node(**node_data)

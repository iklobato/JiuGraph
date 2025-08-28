from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Tuple

import json
import numpy as np

from bjj.ontology import ENUMS
from bjj.schema import Node

# Fixed member order for all encodings
MEMBER_ORDER: List[Tuple[str, str]] = [
    ("A", "RA"), ("A", "LA"), ("A", "RL"), ("A", "LL"), ("A", "TORSO"), ("A", "HEAD"),
    ("B", "RA"), ("B", "LA"), ("B", "RL"), ("B", "LL"), ("B", "TORSO"), ("B", "HEAD"),
]

# Unified action space: [ArmActions | LegActions | TorsoActions | HeadActions]
ACTION_SIZES = (
    len(ENUMS["ArmActions"].labels),
    len(ENUMS["LegActions"].labels),
    len(ENUMS["TorsoActions"].labels),
    len(ENUMS["HeadActions"].labels),
)
TOTAL_ACTIONS = sum(ACTION_SIZES)
ARM_SLICE = slice(0, ACTION_SIZES[0])
LEG_SLICE = slice(ACTION_SIZES[0], ACTION_SIZES[0] + ACTION_SIZES[1])
TORSO_SLICE = slice(ACTION_SIZES[0] + ACTION_SIZES[1], ACTION_SIZES[0] + ACTION_SIZES[1] + ACTION_SIZES[2])
HEAD_SLICE = slice(TORSO_SLICE.stop, TOTAL_ACTIONS)

# Feature channels union across all types to a single width
FEATURE_SLICES: Dict[str, slice] = {}
_feat_offset = 0

# Arm channels
ARM_ROLE = slice(_feat_offset, _feat_offset + len(ENUMS["ArmRoles"].labels)); _feat_offset = ARM_ROLE.stop
ARM_CONTACT = slice(_feat_offset, _feat_offset + len(ENUMS["ArmContacts"].labels)); _feat_offset = ARM_CONTACT.stop
ARM_GRIP = slice(_feat_offset, _feat_offset + len(ENUMS["ArmGrips"].labels)); _feat_offset = ARM_GRIP.stop
ARM_STRUCTURE = slice(_feat_offset, _feat_offset + len(ENUMS["ArmStructure"].labels)); _feat_offset = ARM_STRUCTURE.stop
ARM_RISKS = slice(_feat_offset, _feat_offset + len(ENUMS["ArmRisks"].labels)); _feat_offset = ARM_RISKS.stop

# Leg channels
LEG_ROLE = slice(_feat_offset, _feat_offset + len(ENUMS["LegRoles"].labels)); _feat_offset = LEG_ROLE.stop
LEG_CONTACT = slice(_feat_offset, _feat_offset + len(ENUMS["LegContacts"].labels)); _feat_offset = LEG_CONTACT.stop
LEG_STRUCTURE = slice(_feat_offset, _feat_offset + len(ENUMS["LegStructure"].labels)); _feat_offset = LEG_STRUCTURE.stop
LEG_RISKS = slice(_feat_offset, _feat_offset + len(ENUMS["LegRisks"].labels)); _feat_offset = LEG_RISKS.stop

# Torso/head whole-state channels
TORSO_POSTURE = slice(_feat_offset, _feat_offset + len(ENUMS["TorsoPosture"].labels)); _feat_offset = TORSO_POSTURE.stop
TORSO_ORIENT = slice(_feat_offset, _feat_offset + len(ENUMS["TorsoOrientation"].labels)); _feat_offset = TORSO_ORIENT.stop
TORSO_WEIGHT = slice(_feat_offset, _feat_offset + len(ENUMS["TorsoWeightBias"].labels)); _feat_offset = TORSO_WEIGHT.stop
HEAD_POSTURE = slice(_feat_offset, _feat_offset + len(ENUMS["HeadPosture"].labels)); _feat_offset = HEAD_POSTURE.stop
HEAD_CONN = slice(_feat_offset, _feat_offset + len(ENUMS["HeadConnection"].labels)); _feat_offset = HEAD_CONN.stop

FEATURE_DIM = _feat_offset


def _encode_member_features(fighter: Mapping, member_key: str) -> np.ndarray:
    v = np.zeros(FEATURE_DIM, dtype=np.float32)
    ws = fighter["whole_state"]
    if member_key in ("RA", "LA"):
        attrs = fighter["members_position"][member_key]
        if attrs.get("role") is not None:
            v[ARM_ROLE.start + ENUMS["ArmRoles"].to_index(attrs["role"]) ] = 1.0
        if attrs.get("contact") is not None:
            v[ARM_CONTACT.start + ENUMS["ArmContacts"].to_index(attrs["contact"]) ] = 1.0
        if attrs.get("grip") is not None:
            v[ARM_GRIP.start + ENUMS["ArmGrips"].to_index(attrs["grip"]) ] = 1.0
        for s in attrs.get("structure", []):
            v[ARM_STRUCTURE.start + ENUMS["ArmStructure"].to_index(s)] = 1.0
        for r in attrs.get("risks", []):
            v[ARM_RISKS.start + ENUMS["ArmRisks"].to_index(r)] = 1.0
    elif member_key in ("RL", "LL"):
        attrs = fighter["members_position"][member_key]
        if attrs.get("role") is not None:
            v[LEG_ROLE.start + ENUMS["LegRoles"].to_index(attrs["role"]) ] = 1.0
        if attrs.get("contact") is not None:
            v[LEG_CONTACT.start + ENUMS["LegContacts"].to_index(attrs["contact"]) ] = 1.0
        for s in attrs.get("structure", []):
            v[LEG_STRUCTURE.start + ENUMS["LegStructure"].to_index(s)] = 1.0
        for r in attrs.get("risks", []):
            v[LEG_RISKS.start + ENUMS["LegRisks"].to_index(r)] = 1.0
    elif member_key == "TORSO":
        v[TORSO_POSTURE.start + ENUMS["TorsoPosture"].to_index(ws["torso_posture"]) ] = 1.0
        v[TORSO_ORIENT.start + ENUMS["TorsoOrientation"].to_index(ws["torso_orientation"]) ] = 1.0
        v[TORSO_WEIGHT.start + ENUMS["TorsoWeightBias"].to_index(ws["torso_weight_bias"]) ] = 1.0
    elif member_key == "HEAD":
        v[HEAD_POSTURE.start + ENUMS["HeadPosture"].to_index(ws["head_posture"]) ] = 1.0
        v[HEAD_CONN.start + ENUMS["HeadConnection"].to_index(ws["head_connection"]) ] = 1.0
    return v


def _encode_member_actions_mask(fighter: Mapping, member_key: str, blocked: bool) -> np.ndarray:
    mask = np.zeros(TOTAL_ACTIONS, dtype=np.float32)
    if blocked:
        return mask
    poss = fighter["members_possibilities"][member_key]
    if member_key in ("RA", "LA"):
        base = ARM_SLICE.start
        for a in poss:
            mask[base + ENUMS["ArmActions"].to_index(a)] = 1.0
    elif member_key in ("RL", "LL"):
        base = LEG_SLICE.start
        for a in poss:
            mask[base + ENUMS["LegActions"].to_index(a)] = 1.0
    elif member_key == "TORSO":
        base = TORSO_SLICE.start
        for a in poss:
            mask[base + ENUMS["TorsoActions"].to_index(a)] = 1.0
    elif member_key == "HEAD":
        base = HEAD_SLICE.start
        for a in poss:
            mask[base + ENUMS["HeadActions"].to_index(a)] = 1.0
    return mask


def encode_node(node: Node | Mapping) -> Dict[str, np.ndarray]:
    """Encode a Node into feature tensors.

    Returns a dict with:
      - members_features: [12, FEATURE_DIM]
      - legal_action_mask: [12, TOTAL_ACTIONS]
      - blocked_mask: [12]
      - interlocks: [len(Interlocks)]
      - macro_position: [len(MacroPositions)]
    """
    if isinstance(node, Node):
        node_map = json.loads(node.model_dump_json())  # type: ignore[name-defined]
    else:
        node_map = node
    members_features = np.zeros((len(MEMBER_ORDER), FEATURE_DIM), dtype=np.float32)
    legal_action_mask = np.zeros((len(MEMBER_ORDER), TOTAL_ACTIONS), dtype=np.float32)
    blocked_mask = np.zeros((len(MEMBER_ORDER),), dtype=np.float32)

    for idx, (actor, mkey) in enumerate(MEMBER_ORDER):
        fighter = node_map["fighters"][actor]
        members_features[idx] = _encode_member_features(fighter, mkey)
        blocked = bool(fighter["members_blocked"][mkey])
        blocked_mask[idx] = 1.0 if blocked else 0.0
        legal_action_mask[idx] = _encode_member_actions_mask(fighter, mkey, blocked)

    interlocks_vec = np.zeros(len(ENUMS["Interlocks"].labels), dtype=np.float32)
    for inter in node_map["interlocks_used"]:
        interlocks_vec[ENUMS["Interlocks"].to_index(inter)] = 1.0

    macro_vec = np.zeros(len(ENUMS["MacroPositions"].labels), dtype=np.float32)
    macro_vec[ENUMS["MacroPositions"].to_index(node_map["labels"]["macro_position"])] = 1.0

    return {
        "members_features": members_features,
        "legal_action_mask": legal_action_mask,
        "blocked_mask": blocked_mask,
        "interlocks": interlocks_vec,
        "macro_position": macro_vec,
    }


def collate_batch(batch: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    members_features = np.stack([b["members_features"] for b in batch], axis=0)
    legal_action_mask = np.stack([b["legal_action_mask"] for b in batch], axis=0)
    blocked_mask = np.stack([b["blocked_mask"] for b in batch], axis=0)
    interlocks = np.stack([b["interlocks"] for b in batch], axis=0)
    macro_position = np.stack([b["macro_position"] for b in batch], axis=0)
    return {
        "members_features": members_features,
        "legal_action_mask": legal_action_mask,
        "blocked_mask": blocked_mask,
        "interlocks": interlocks,
        "macro_position": macro_position,
    }

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from bjj.ontology import VERSION
from bjj.schema import Edge, FighterState, MemberAttributes, Node, WholeState


@dataclass
class SequenceConfig:
    length: int = 10


def _default_whole_state() -> WholeState:
    return WholeState(
        torso_posture="NEUTRAL",
        torso_orientation="SQUARE",
        torso_weight_bias="CENTERED",
        head_posture="NEUTRAL",
        head_connection="NONE",
    )


def _blank_attrs() -> MemberAttributes:
    return MemberAttributes(role=None, contact=None, grip=None, structure=[], risks=[])


def _default_fighter_state(is_guard_player: bool) -> FighterState:
    # Heuristic defaults
    if is_guard_player:
        # On bottom, hooks inside, some frames
        members_position = {
            "RA": MemberAttributes(role="GRIP", contact="OPP_WRIST", grip="WRIST", structure=["ELBOW_BENT"], risks=[]),
            "LA": MemberAttributes(role="FRAME", contact="OPP_NECK", grip="NONE", structure=["ELBOW_BENT"], risks=[]),
            "RL": MemberAttributes(role="HOOK_INSIDE", contact="OPP_HIP", grip=None, structure=["KNEE_BENT"], risks=[]),
            "LL": MemberAttributes(role="HOOK_INSIDE", contact="OPP_HIP", grip=None, structure=["KNEE_BENT"], risks=[]),
            "TORSO": _blank_attrs(),
            "HEAD": _blank_attrs(),
        }
        members_possibilities = {
            "RA": ["BREAK_GRIP", "REACH_COLLAR"],
            "LA": ["FRAME_NECK"],
            "RL": ["CLAMP_TIGHTER", "OPEN_GUARD"],
            "LL": ["CLAMP_TIGHTER"],
            "TORSO": ["HIP_ESCAPE", "ANGLE_LEFT", "ANGLE_RIGHT"],
            "HEAD": ["CHIN_TUCK"],
        }
    else:
        # On top in guard, base wider/
        members_position = {
            "RA": MemberAttributes(role="FREE", contact="NONE", grip="NONE", structure=[], risks=[]),
            "LA": MemberAttributes(role="FREE", contact="NONE", grip="NONE", structure=[], risks=[]),
            "RL": MemberAttributes(role="BASE", contact="OPP_HIP", grip=None, structure=["KNEE_BENT"], risks=[]),
            "LL": MemberAttributes(role="BASE", contact="OPP_HIP", grip=None, structure=["KNEE_BENT"], risks=[]),
            "TORSO": _blank_attrs(),
            "HEAD": _blank_attrs(),
        }
        members_possibilities = {
            "RA": ["POST_ON_MAT"],
            "LA": ["POST_ON_MAT"],
            "RL": ["BASE_WIDER"],
            "LL": ["BASE_WIDER"],
            "TORSO": ["POSTURE_UP", "DROP_WEIGHT"],
            "HEAD": ["POST_HEAD"],
        }
    members_blocked = {k: False for k in ["RA", "LA", "RL", "LL", "TORSO", "HEAD"]}
    return FighterState(
        whole_state=_default_whole_state(),
        members_position=members_position,  # type: ignore[arg-type]
        members_possibilities=members_possibilities,  # type: ignore[arg-type]
        members_blocked=members_blocked,
    )


def _base_node(node_id: str, macro: str, t: int, a_guard: bool) -> Dict:
    interlocks = ["INSIDE_HOOK"]
    fighters = {
        "A": _default_fighter_state(is_guard_player=a_guard),
        "B": _default_fighter_state(is_guard_player=not a_guard),
    }
    # position family: around guard/armbar
    node = Node(
        node_id=node_id,
        position_family=macro,
        timestamp=float(t),
        fighters=fighters,  # type: ignore[arg-type]
        interlocks_used=interlocks,
        labels={"macro_position": macro, "threat_tags": []},
        meta={
            "source_video_id": "synth",
            "frame_idx": t,
            "annotator_id": "synth",
            "schema_version": VERSION,
        },
    )
    return json.loads(node.model_dump_json())


def _apply_two_on_one(node: Dict, control_by_a: bool = True) -> None:
    # Add two-on-one interlock and block B.RA if A controls
    if "TWO_ON_ONE" not in node["interlocks_used"]:
        node["interlocks_used"].append("TWO_ON_ONE")
    target = "B" if control_by_a else "A"
    node["fighters"][target]["members_blocked"]["RA"] = True
    ra = node["fighters"][target]["members_position"]["RA"]
    if "KIMURA_LINE" not in ra["risks"]:
        ra["risks"].append("KIMURA_LINE")


def _maybe_high_guard(node: Dict) -> None:
    # Move macro toward HIGH_GUARD sometimes
    node["labels"]["macro_position"] = "HIGH_GUARD"
    node["position_family"] = "HIGH_GUARD"


def _maybe_armbar(node: Dict) -> None:
    node["labels"]["macro_position"] = "ARM_BAR"
    node["position_family"] = "ARM_BAR"


def _edge(
    eid: str,
    from_id: str,
    to_id: str,
    actor: str,
    inter_add: List[str],
    inter_del: List[str],
    label: str,
) -> Dict:
    # Simple deltas: actor uses actions consistent with role
    deltas = {
        "A": {"RA": [], "LA": [], "RL": [], "LL": [], "TORSO": [], "HEAD": []},
        "B": {"RA": [], "LA": [], "RL": [], "LL": [], "TORSO": [], "HEAD": []},
    }
    if actor == "A":
        deltas["A"]["RL"].append("CLAMP_TIGHTER")
        deltas["A"]["TORSO"].append("ANGLE_LEFT")
    else:
        deltas["B"]["TORSO"].append("POSTURE_UP")
        deltas["B"]["RA"].append("POST_ON_MAT")

    edge = Edge(
        edge_id=eid,
        from_node=from_id,
        to_node=to_id,
        actor=actor,  # type: ignore[arg-type]
        deltas=deltas,  # type: ignore[arg-type]
        interlocks_add=inter_add,
        interlocks_del=inter_del,
        edge_label=label,
        quality={"is_success": True, "advantage_delta": 0.0},
    )
    return json.loads(edge.model_dump_json())


def make_synthetic(root_dir: str | Path, n_sequences: int = 30, seed: int = 7) -> Tuple[Path, Path]:
    """Generate deterministic synthetic nodes/edges JSONL.

    Returns the paths to nodes.jsonl and edges.jsonl.
    """
    random.seed(seed)
    root = Path(root_dir)
    nodes_dir = root / "data" / "nodes"
    edges_dir = root / "data" / "edges"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    edges_dir.mkdir(parents=True, exist_ok=True)

    nodes_path = nodes_dir / "synth.jsonl"
    edges_path = edges_dir / "synth.jsonl"

    node_lines: List[str] = []
    edge_lines: List[str] = []

    node_counter = 0
    edge_counter = 0

    for s in range(n_sequences):
        a_guard = True  # A starts in guard
        seq_len = 10
        # initial macro in closed guard
        curr_node = _base_node(f"n{node_counter}", "CLOSED_GUARD", 0, a_guard)
        node_lines.append(json.dumps(curr_node))
        prev_id = curr_node["node_id"]
        node_counter += 1
        next_actor = "A"
        two_on_one_active = False

        for t in range(1, seq_len + 1):
            # create next node based on previous and actor
            new_node = _base_node(f"n{node_counter}", curr_node["labels"]["macro_position"], t, a_guard)

            inter_add: List[str] = []
            inter_del: List[str] = []
            edge_label = ""

            if next_actor == "A":
                # sometimes add two-on-one and maybe advance guard
                if not two_on_one_active and (t % 3 == 1):
                    _apply_two_on_one(new_node, control_by_a=True)
                    inter_add.append("TWO_ON_ONE")
                    edge_label = "A sets two on one"
                    two_on_one_active = True
                elif two_on_one_active and (t % 4 == 1):
                    _maybe_high_guard(new_node)
                    edge_label = "A climbs to high guard"
                else:
                    edge_label = "A adjusts guard"
            else:
                # B reacts: posture up; if A advanced, B may try to free arm (no-op here)
                if two_on_one_active and (t % 3 == 2):
                    # keep constraints; still blocked
                    edge_label = "B postures to resist"
                else:
                    edge_label = "B stabilizes"

            # possibility: finish to armbar late in sequence
            if t == seq_len and two_on_one_active and next_actor == "A":
                _maybe_armbar(new_node)
                edge_label = "A transitions to armbar"

            node_lines.append(json.dumps(new_node))
            edge = _edge(f"e{edge_counter}", prev_id, new_node["node_id"], next_actor, inter_add, inter_del, edge_label)
            edge_lines.append(json.dumps(edge))

            prev_id = new_node["node_id"]
            curr_node = new_node
            node_counter += 1
            edge_counter += 1
            next_actor = "B" if next_actor == "A" else "A"

    nodes_path.write_text("\n".join(node_lines) + "\n", encoding="utf-8")
    edges_path.write_text("\n".join(edge_lines) + "\n", encoding="utf-8")
    return nodes_path, edges_path

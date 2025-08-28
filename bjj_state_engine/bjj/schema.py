from __future__ import annotations

from typing import Dict, List, Literal, Mapping, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from .ontology import VERSION, ENUMS

Actor = Literal["A", "B"]
MemberKey = Literal["RA", "LA", "RL", "LL", "TORSO", "HEAD"]


class WholeState(BaseModel):
    torso_posture: str
    torso_orientation: str
    torso_weight_bias: str
    head_posture: str
    head_connection: str


class MemberAttributes(BaseModel):
    role: Optional[str] = None
    contact: Optional[str] = None
    grip: Optional[str] = None
    structure: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)


class FighterState(BaseModel):
    whole_state: WholeState
    members_position: Dict[MemberKey, MemberAttributes]
    members_possibilities: Dict[MemberKey, List[str]]
    members_blocked: Dict[MemberKey, bool]

    @field_validator("members_position")
    @classmethod
    def validate_member_keys(cls, v: Mapping[str, MemberAttributes]):
        required = set(["RA", "LA", "RL", "LL", "TORSO", "HEAD"])
        if set(v.keys()) != required:
            raise ValueError("members_position must have keys RA, LA, RL, LL, TORSO, HEAD")
        return v

    @field_validator("members_possibilities", "members_blocked")
    @classmethod
    def validate_member_keys_maps(cls, v: Mapping[str, object]):
        required = set(["RA", "LA", "RL", "LL", "TORSO", "HEAD"])
        if set(v.keys()) != required:
            raise ValueError("members_* must have keys RA, LA, RL, LL, TORSO, HEAD")
        return v


class Node(BaseModel):
    node_id: str
    position_family: str
    timestamp: float
    fighters: Dict[Actor, FighterState]
    interlocks_used: List[str]
    labels: Dict[str, object]
    meta: Dict[str, object]

    @model_validator(mode="after")
    def check_enums_and_meta(self):
        # Schema version
        ver = self.meta.get("schema_version") if isinstance(self.meta, dict) else None
        if ver != VERSION:
            raise ValueError(f"schema_version must be {VERSION}")
        # Basic checks for enums
        # whole_state enums
        for fighter in self.fighters.values():
            ws = fighter.whole_state
            _ = ENUMS["TorsoPosture"].to_index(ws.torso_posture)
            _ = ENUMS["TorsoOrientation"].to_index(ws.torso_orientation)
            _ = ENUMS["TorsoWeightBias"].to_index(ws.torso_weight_bias)
            _ = ENUMS["HeadPosture"].to_index(ws.head_posture)
            _ = ENUMS["HeadConnection"].to_index(ws.head_connection)
            # members_position
            for mkey, attrs in fighter.members_position.items():
                if mkey in ("RA", "LA"):
                    if attrs.role is not None:
                        _ = ENUMS["ArmRoles"].to_index(attrs.role)
                    if attrs.contact is not None:
                        _ = ENUMS["ArmContacts"].to_index(attrs.contact)
                    if attrs.grip is not None:
                        _ = ENUMS["ArmGrips"].to_index(attrs.grip)
                    for s in attrs.structure:
                        _ = ENUMS["ArmStructure"].to_index(s)
                    for r in attrs.risks:
                        _ = ENUMS["ArmRisks"].to_index(r)
                elif mkey in ("RL", "LL"):
                    if attrs.role is not None:
                        _ = ENUMS["LegRoles"].to_index(attrs.role)
                    if attrs.contact is not None:
                        _ = ENUMS["LegContacts"].to_index(attrs.contact)
                    if attrs.grip is not None:
                        pass  # legs don't use grips enum here
                    for s in attrs.structure:
                        _ = ENUMS["LegStructure"].to_index(s)
                    for r in attrs.risks:
                        _ = ENUMS["LegRisks"].to_index(r)
                elif mkey in ("TORSO", "HEAD"):
                    # TORSO/HEAD use whole_state; allow empty attrs
                    pass
                else:
                    raise ValueError("Invalid member key")
            # possibilities
            for mkey, actions in fighter.members_possibilities.items():
                if mkey in ("RA", "LA"):
                    for a in actions:
                        _ = ENUMS["ArmActions"].to_index(a)
                elif mkey in ("RL", "LL"):
                    for a in actions:
                        _ = ENUMS["LegActions"].to_index(a)
                elif mkey == "TORSO":
                    for a in actions:
                        _ = ENUMS["TorsoActions"].to_index(a)
                elif mkey == "HEAD":
                    for a in actions:
                        _ = ENUMS["HeadActions"].to_index(a)
        # interlocks
        for inter in self.interlocks_used:
            _ = ENUMS["Interlocks"].to_index(inter)
        # labels
        if not isinstance(self.labels, dict) or "macro_position" not in self.labels:
            raise ValueError("labels must contain macro_position")
        _ = ENUMS["MacroPositions"].to_index(self.labels["macro_position"])  # type: ignore[index]
        if "threat_tags" in self.labels and not isinstance(self.labels["threat_tags"], list):
            raise ValueError("threat_tags must be a list if present")
        # meta required keys
        req = {"source_video_id", "frame_idx", "annotator_id", "schema_version"}
        if not req.issubset(set(self.meta.keys())):
            raise ValueError("meta missing required keys")
        return self


class EdgeQuality(BaseModel):
    is_success: bool
    advantage_delta: float


class Edge(BaseModel):
    edge_id: str
    from_node: str
    to_node: str
    actor: Actor
    deltas: Dict[Actor, Dict[MemberKey, List[str]]]
    interlocks_add: List[str] = Field(default_factory=list)
    interlocks_del: List[str] = Field(default_factory=list)
    edge_label: str
    quality: EdgeQuality

    @model_validator(mode="after")
    def check_enums(self):
        # actors present in deltas
        if set(self.deltas.keys()) != {"A", "B"}:
            raise ValueError("deltas must have A and B keys")
        # Validate delta atomic strings per member namespace (actions or attribute changes)
        for actor_key, member_map in self.deltas.items():
            for mkey, changes in member_map.items():
                # Allow a limited vocabulary: either action enums or attribute changes like ROLE:FREE
                for ch in changes:
                    if ":" in ch:
                        # attribute change like ROLE:FREE or CONTACT:OPP_WRIST
                        field, val = ch.split(":", 1)
                        field = field.upper()
                        if mkey in ("RA", "LA"):
                            if field == "ROLE":
                                _ = ENUMS["ArmRoles"].to_index(val)
                            elif field == "CONTACT":
                                _ = ENUMS["ArmContacts"].to_index(val)
                            elif field == "GRIP":
                                _ = ENUMS["ArmGrips"].to_index(val)
                            elif field == "STRUCTURE+" or field == "STRUCTURE-":
                                _ = ENUMS["ArmStructure"].to_index(val)
                            elif field == "RISK+" or field == "RISK-":
                                _ = ENUMS["ArmRisks"].to_index(val)
                            else:
                                raise ValueError(f"Unknown arm delta field {field}")
                        elif mkey in ("RL", "LL"):
                            if field == "ROLE":
                                _ = ENUMS["LegRoles"].to_index(val)
                            elif field == "CONTACT":
                                _ = ENUMS["LegContacts"].to_index(val)
                            elif field == "STRUCTURE+" or field == "STRUCTURE-":
                                _ = ENUMS["LegStructure"].to_index(val)
                            elif field == "RISK+" or field == "RISK-":
                                _ = ENUMS["LegRisks"].to_index(val)
                            else:
                                raise ValueError(f"Unknown leg delta field {field}")
                        elif mkey in ("TORSO", "HEAD"):
                            # Allow actions as deltas or whole-state fields
                            if field in {"TORSO_POSTURE", "TORSO_ORIENTATION", "TORSO_WEIGHT_BIAS", "HEAD_POSTURE", "HEAD_CONNECTION"}:
                                # validate against ontology
                                mapping = {
                                    "TORSO_POSTURE": "TorsoPosture",
                                    "TORSO_ORIENTATION": "TorsoOrientation",
                                    "TORSO_WEIGHT_BIAS": "TorsoWeightBias",
                                    "HEAD_POSTURE": "HeadPosture",
                                    "HEAD_CONNECTION": "HeadConnection",
                                }
                                _ = ENUMS[mapping[field]].to_index(val)
                            else:
                                raise ValueError(f"Unknown torso/head delta field {field}")
                        else:
                            raise ValueError("Invalid member key in deltas")
                    else:
                        # treat as action name
                        if mkey in ("RA", "LA"):
                            _ = ENUMS["ArmActions"].to_index(ch)
                        elif mkey in ("RL", "LL"):
                            _ = ENUMS["LegActions"].to_index(ch)
                        elif mkey == "TORSO":
                            _ = ENUMS["TorsoActions"].to_index(ch)
                        elif mkey == "HEAD":
                            _ = ENUMS["HeadActions"].to_index(ch)
        # interlocks
        for inter in self.interlocks_add + self.interlocks_del:
            _ = ENUMS["Interlocks"].to_index(inter)
        return self

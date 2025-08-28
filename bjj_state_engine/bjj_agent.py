#!/usr/bin/env python3
# bjj_agent.py — single-file BJJ ML agent (dataset + model + training + inference)
import json, os, math, random, argparse, sys
from typing import List, Dict, Any, Tuple
from collections import defaultdict

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception:
    torch = None
    nn = None
    Dataset = object
    DataLoader = None

ONTO = {
    "Members": ["RA","LA","RL","LL","TORSO","HEAD"],
    "ArmRoles":["FREE","POST","FRAME","" + "GRIP","UNDERHOOK","OVERHOOK","PUMMEL","TRAP","ATTACK"],
    "ArmContacts":["NONE","SELF","OPP_WRIST","OPP_ELBOW","OPP_UPPERARM","OPP_SHOULDER","OPP_NECK","OPP_TORSO","OPP_HIP","OPP_SHIN","OPP_THIGH","OPP_ANKLE","GI_COLLAR","GI_SLEEVE","GI_BELT","GI_PANT","GI_LAPEL"],
    "ArmGrips":["NONE","C_GRIP","GABLE","S_GRIP","PALM_TO_PALM","FIGURE_FOUR","WRIST","COLLAR","BELT","PANT","LAPEL_WRAP"],
    "ArmStructure":["ELBOW_BENT","ELBOW_EXTENDED","ACROSS_CENTERLINE","SHOULDER_IR","SHOULDER_ER","SHOULDER_ABD","SHOULDER_ADD","FOREARM_PRO","FOREARM_SUP","INSIDE_PATH","OUTSIDE_PATH","BEHIND_BACK"],
    "ArmRisks":["ARMBAR_LINE","KIMURA_LINE","AMERICANA_LINE","ARM_IN_CHOKE"],
    "LegRoles":["BASE","HOOK_INSIDE","HOOK_OUTSIDE","HOOK_BFLY","CLAMP","KNEE_SHIELD","LOCK_TRIANGLE","LOCK_BODY_TRIANGLE","REAP","X_GUARD","SINGLE_X"],
    "LegContacts":["NONE","OPP_HIP","OPP_THIGH","OPP_SHIN","OPP_ANKLE","OPP_TORSO","OPP_NECK","GI_PANT"],
    "LegStructure":["KNEE_BENT","KNEE_EXTENDED","INSIDE_LINE","OUTSIDE_LINE","ACROSS_CENTERLINE","HIP_IR","HIP_ER","ANKLES_CROSSED","ANKLES_FIG4"],
    "LegRisks":["HEEL_EXPOSED","KNEEBAR_LINE","STRAIGHT_ANKLE_LINE","TOE_HOLD_LINE"],
    "TorsoPosture":["TALL","NEUTRAL","BROKEN","SIDE_CRUNCH_L","SIDE_CRUNCH_R"],
    "TorsoOrientation":["SQUARE","ANGLED_45","PERPENDICULAR","BACK_EXPOSED"],
    "TorsoWeightBias":["CENTERED","HEAVY_HIPS","HEAVY_CHEST"],
    "HeadPosture":["NEUTRAL","TUCKED","LOOK_L","LOOK_R","POSTED"],
    "HeadConnection":["NONE","WRAPPED_FRONT","RNC_LINE","CROSSFACE_APPLIED"],
    "Interlocks":["TWO_ON_ONE","UNDERHOOK","OVERHOOK","SEATBELT","CHEST_TO_CHEST","HIP_CLAMP","TRIANGLE_LOCK","BODY_TRIANGLE_LOCK","FIGURE_FOUR","X_GUARD_HOOK","INSIDE_HOOK","OUTSIDE_HOOK","BFLY_HOOK","REAP","GUILLOTINE_WRAP","ARM_TRIANGLE_LINE","ARMBAR_LOCK"],
    "ArmActions":["REACH_COLLAR","REACH_WRIST","PUMMEL_IN","PUMMEL_OUT","DRAG_ACROSS","POST_ON_MAT","FRAME_NECK","FIGURE_FOUR_SET","BREAK_GRIP","RETRACT_ELBOW","EXTEND_ARM","ADJUST_ANGLE_TORSO"],
    "LegActions":["CLAMP_TIGHTER","OPEN_GUARD","CLIMB_HIGH","SWING_OVER_HEAD","INSIDE_HOOK_IN","INSIDE_HOOK_OUT","BASE_WIDER","STEP_TO_STACK","REAP_LINE","TRIANGLE_LOCK_SET"],
    "TorsoActions":["ANGLE_LEFT","ANGLE_RIGHT","HIP_ESCAPE","BRIDGE","POSTURE_UP","DROP_WEIGHT"],
    "HeadActions":["CHIN_TUCK","LOOK_AWAY","POST_HEAD","PULL_DOWN"],
    "MacroPositions":["CLOSED_GUARD","OPEN_GUARD","HIGH_GUARD","HALF_GUARD","SIDE_CONTROL","MOUNT","BACK_CONTROL","ARM_BAR","TRIANGLE","KNEE_CUT_PASS"]
}
IDX = {k:{v:i for i,v in enumerate(vs)} for k,vs in ONTO.items()}

def default_member_pos(is_arm:bool):
    if is_arm:
        return {"role":"FREE","contact":"NONE","grip":"NONE","structure":[],"risks":[]}
    else:
        return {"role":"BASE","contact":"NONE","structure":[],"risks":[]}

def empty_members_state():
    return {
        "RA": default_member_pos(True),
        "LA": default_member_pos(True),
        "RL": default_member_pos(False),
        "LL": default_member_pos(False),
        "TORSO": {},
        "HEAD": {}
    }

def synth_closed_guard_node(node_id:str, angle_right:bool=False) -> Dict[str,Any]:
    A = {
      "whole_state": {"torso_posture":"NEUTRAL","torso_orientation":"ANGLED_45" if angle_right else "SQUARE",
                      "torso_weight_bias":"CENTERED","head_posture":"TUCKED","head_connection":"NONE"},
      "members_position": empty_members_state(),
      "members_possibilities": defaultdict(list),
      "members_blocked": {"RA":False,"LA":False,"RL":False,"LL":False,"TORSO":False,"HEAD":False}
    }
    B = {
      "whole_state": {"torso_posture":"TALL","torso_orientation":"SQUARE",
                      "torso_weight_bias":"CENTERED","head_posture":"NEUTRAL","head_connection":"NONE"},
      "members_position": empty_members_state(),
      "members_possibilities": defaultdict(list),
      "members_blocked": {"RA":False,"LA":False,"RL":False,"LL":False,"TORSO":False,"HEAD":False}
    }
    A["members_position"]["RA"].update({"role":"GRIP","contact":"GI_COLLAR","grip":"COLLAR","structure":["ELBOW_BENT"]})
    A["members_position"]["LA"].update({"role":"GRIP","contact":"OPP_WRIST","grip":"WRIST","structure":["ELBOW_BENT"]})
    A["members_position"]["RL"].update({"role":"CLAMP","contact":"OPP_TORSO","structure":["KNEE_BENT"]})
    A["members_position"]["LL"].update({"role":"CLAMP","contact":"OPP_TORSO","structure":["KNEE_BENT"]})
    B["members_position"]["RA"].update({"role":"POST","contact":"OPP_TORSO","structure":["ELBOW_EXTENDED"],"risks":["ARMBAR_LINE","KIMURA_LINE"]})
    B["members_position"]["RL"].update({"role":"BASE","contact":"NONE","structure":["KNEE_BENT"]})
    B["members_position"]["LL"].update({"role":"BASE","contact":"NONE","structure":["KNEE_BENT"]})
    A["members_possibilities"]["RA"] = ["REACH_WRIST","FRAME_NECK","FIGURE_FOUR_SET"]
    A["members_possibilities"]["LA"] = ["DRAG_ACROSS","RETRACT_ELBOW","BREAK_GRIP"]
    A["members_possibilities"]["RL"] = ["CLAMP_TIGHTER","OPEN_GUARD","CLIMB_HIGH"]
    A["members_possibilities"]["LL"] = ["CLAMP_TIGHTER","OPEN_GUARD","CLIMB_HIGH"]
    A["members_possibilities"]["TORSO"] = ["ANGLE_RIGHT","HIP_ESCAPE"]
    A["members_possibilities"]["HEAD"] = ["CHIN_TUCK"]
    B["members_possibilities"]["RA"] = ["RETRACT_ELBOW","BREAK_GRIP","POST_ON_MAT"]
    B["members_possibilities"]["LA"] = ["BREAK_GRIP","FRAME_NECK"]
    B["members_possibilities"]["RL"] = ["BASE_WIDER","STEP_TO_STACK"]
    B["members_possibilities"]["LL"] = ["BASE_WIDER","STEP_TO_STACK"]
    B["members_possibilities"]["TORSO"] = ["POSTURE_UP","DROP_WEIGHT"]
    B["members_possibilities"]["HEAD"] = ["LOOK_L","LOOK_R"]
    B["members_blocked"]["RA"] = True
    node = {
        "node_id": node_id,
        "position_family": "CLOSED_GUARD",
        "view":"TOP",
        "timestamp": 0.0,
        "fighters":{"A":A,"B":B},
        "interlocks_used":["TWO_ON_ONE"],
        "labels":{"macro_position":"CLOSED_GUARD","threat_tags":["ARMBAR_LINE","KIMURA_LINE"]},
        "meta":{"source_video_id":"synth","frame_idx":0,"annotator_id":"synth","schema_version":"1.0.0"}
    }
    return node

def synth_high_guard_from(prev:Dict[str,Any], node_id:str) -> Dict[str,Any]:
    import copy
    n = copy.deepcopy(prev)
    n["node_id"] = node_id
    n["position_family"] = "HIGH_GUARD"
    n["fighters"]["A"]["whole_state"]["torso_orientation"] = "ANGLED_45"
    A = n["fighters"]["A"]["members_position"]; B = n["fighters"]["B"]["members_position"]
    A["RL"]["role"]="CLAMP"; A["LL"]["role"]="CLAMP"
    B["RA"]["structure"] = ["ELBOW_BENT","ACROSS_CENTERLINE"]
    n["interlocks_used"] = ["TWO_ON_ONE"]
    n["labels"]["macro_position"] = "HIGH_GUARD"
    return n

def synth_armbar_from(prev:Dict[str,Any], node_id:str) -> Dict[str,Any]:
    import copy
    n = copy.deepcopy(prev)
    n["node_id"] = node_id
    n["position_family"] = "ARM_BAR"
    n["fighters"]["A"]["whole_state"]["torso_orientation"] = "PERPENDICULAR"
    A = n["fighters"]["A"]["members_position"]; B = n["fighters"]["B"]["members_position"]
    A["RL"]["role"] = "LOCK_TRIANGLE"; A["LL"]["role"]="CLAMP"
    B["RA"]["structure"] = ["ELBOW_EXTENDED"]
    n["interlocks_used"] = ["ARMBAR_LOCK"]
    n["labels"]["macro_position"] = "ARM_BAR"
    return n

def make_synth_sequence(seq_id:int):
    nodes = []
    edges = []
    n0 = synth_closed_guard_node(f"{seq_id}_n0", angle_right=False)
    n1 = synth_high_guard_from(n0, f"{seq_id}_n1")
    n2 = synth_armbar_from(n1, f"{seq_id}_n2")
    nodes.extend([n0,n1,n2])
    edges.append({"edge_id":f"{seq_id}_e0","from_node":n0["node_id"],"to_node":n1["node_id"],
                  "actor":"A","deltas":{"A":{"RL":["CLIMB_HIGH"],"LL":["CLAMP_TIGHTER"],"TORSO":["ANGLE_RIGHT"]},"B":{"RA":["ELBOW_EXTENDED->ELBOW_BENT"]}},
                  "interlocks_add":["TWO_ON_ONE"],"interlocks_del":[],
                  "edge_label":"A hip escape and climb","quality":{"is_success":True,"advantage_delta":0.2}})
    edges.append({"edge_id":f"{seq_id}_e1","from_node":n1["node_id"],"to_node":n2["node_id"],
                  "actor":"A","deltas":{"A":{"RL":["SWING_OVER_HEAD"],"TORSO":["PERPENDICULAR"]},"B":{"RA":["ELBOW_BENT->ELBOW_EXTENDED"]}},
                  "interlocks_add":["ARMBAR_LOCK"],"interlocks_del":[],
                  "edge_label":"A armbar entry","quality":{"is_success":True,"advantage_delta":0.4}})
    return nodes, edges

def cmd_make_synth(out:str, n:int, seed:int):
    random.seed(seed)
    nodes=[]; edges=[]
    for i in range(n):
        ns, es = make_synth_sequence(i)
        nodes.extend(ns); edges.extend(es)
    with open(out, "w") as f:
        for nd in nodes:
            f.write(json.dumps({"type":"node","data":nd})+"\n")
        for ed in edges:
            f.write(json.dumps({"type":"edge","data":ed})+"\n")
    print(f"Wrote {len(nodes)} nodes and {len(edges)} edges to {out}")

def one_hot(size, index):
    v = [0.0]*size
    if 0 <= index < size: v[index]=1.0
    return v

def encode_member(member:str, mp:Dict[str,Any]) -> List[float]:
    # Compute target feature length as the maximum across all member encodings
    arm_dim = len(ONTO["ArmRoles"]) + len(ONTO["ArmContacts"])
    leg_dim = len(ONTO["LegRoles"]) + len(ONTO["LegContacts"])
    torso_dim = len(ONTO["TorsoPosture"]) + len(ONTO["TorsoOrientation"]) + len(ONTO["TorsoWeightBias"])
    head_dim = len(ONTO["HeadPosture"]) + len(ONTO["HeadConnection"])
    max_dim = max(arm_dim, leg_dim, torso_dim, head_dim)

    def pad(vec: List[float]) -> List[float]:
        if len(vec) < max_dim:
            vec = vec + [0.0] * (max_dim - len(vec))
        return vec

    if member in ["RA","LA"]:
        role_idx = IDX["ArmRoles"].get(mp.get("role","FREE"), 0)
        cont_idx = IDX["ArmContacts"].get(mp.get("contact","NONE"), 0)
        vec = one_hot(len(ONTO["ArmRoles"]), role_idx) + one_hot(len(ONTO["ArmContacts"]), cont_idx)
        return pad(vec)
    elif member in ["RL","LL"]:
        role_idx = IDX["LegRoles"].get(mp.get("role","BASE"), 0)
        cont_idx = IDX["LegContacts"].get(mp.get("contact","NONE"), 0)
        vec = one_hot(len(ONTO["LegRoles"]), role_idx) + one_hot(len(ONTO["LegContacts"]), cont_idx)
        return pad(vec)
    elif member=="TORSO":
        tp = IDX["TorsoPosture"].get(mp.get("torso_posture","NEUTRAL"), IDX["TorsoPosture"]["NEUTRAL"])
        to = IDX["TorsoOrientation"].get(mp.get("torso_orientation","SQUARE"), 0)
        tw = IDX["TorsoWeightBias"].get(mp.get("torso_weight_bias","CENTERED"), 0)
        vec = one_hot(len(ONTO["TorsoPosture"]), tp)+one_hot(len(ONTO["TorsoOrientation"]), to)+one_hot(len(ONTO["TorsoWeightBias"]), tw)
        return pad(vec)
    elif member=="HEAD":
        hp = IDX["HeadPosture"].get(mp.get("head_posture","NEUTRAL"), 0)
        hc = IDX["HeadConnection"].get(mp.get("head_connection","NONE"), 0)
        vec = one_hot(len(ONTO["HeadPosture"]), hp)+one_hot(len(ONTO["HeadConnection"]), hc)
        return pad(vec)
    return [0.0] * max_dim

def encode_node(node:Dict[str,Any]):
    seq=[]
    A = node["fighters"]["A"]; B = node["fighters"]["B"]
    seq.append(encode_member("RA", A["members_position"]["RA"]))
    seq.append(encode_member("LA", A["members_position"]["LA"]))
    seq.append(encode_member("RL", A["members_position"]["RL"]))
    seq.append(encode_member("LL", A["members_position"]["LL"]))
    seq.append(encode_member("TORSO", {"torso_posture":A["whole_state"]["torso_posture"],
                                       "torso_orientation":A["whole_state"]["torso_orientation"],
                                       "torso_weight_bias":A["whole_state"]["torso_weight_bias"]}))
    seq.append(encode_member("HEAD", {"head_posture":A["whole_state"]["head_posture"],
                                      "head_connection":A["whole_state"]["head_connection"]}))
    seq.append(encode_member("RA", B["members_position"]["RA"]))
    seq.append(encode_member("LA", B["members_position"]["LA"]))
    seq.append(encode_member("RL", B["members_position"]["RL"]))
    seq.append(encode_member("LL", B["members_position"]["LL"]))
    seq.append(encode_member("TORSO", {"torso_posture":B["whole_state"]["torso_posture"],
                                       "torso_orientation":B["whole_state"]["torso_orientation"],
                                       "torso_weight_bias":B["whole_state"]["torso_weight_bias"]}))
    seq.append(encode_member("HEAD", {"head_posture":B["whole_state"]["head_posture"],
                                      "head_connection":B["whole_state"]["head_connection"]}))
    macro = node["labels"]["macro_position"]
    return seq, macro

class JsonlBJJ(Dataset):
    def __init__(self, path:str):
        self.nodes: Dict[str,Dict[str,Any]] = {}
        self.edges: List[Dict[str,Any]] = []
        with open(path,"r") as f:
            for line in f:
                rec = json.loads(line)
                if rec["type"]=="node":
                    n = rec["data"]; self.nodes[n["node_id"]] = n
                else:
                    self.edges.append(rec["data"])
        self.pairs = []
        for e in self.edges:
            if e["from_node"] in self.nodes and e["to_node"] in self.nodes:
                self.pairs.append((self.nodes[e["from_node"]], self.nodes[e["to_node"]], e))
        random.shuffle(self.pairs)

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        n_from, n_to, e = self.pairs[idx]
        x_seq, macro = encode_node(n_from)
        y_actor = 0 if e["actor"]=="A" else 1
        y_macro = IDX["MacroPositions"].get(macro, 0)
        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_actor), torch.tensor(y_macro)

class TinyTransformer(nn.Module):
    def __init__(self, in_dim:int, d_model:int=128, nhead:int=8, nlayers:int=2, num_macro:int= len(ONTO["MacroPositions"])):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.actor_head = nn.Linear(d_model, 2)
        self.macro_head = nn.Linear(d_model, num_macro)

    def forward(self, x):
        h = self.proj(x)
        h = self.enc(h)
        pooled = h.mean(dim=1)
        actor_logits = self.actor_head(pooled)
        macro_logits = self.macro_head(pooled)
        return actor_logits, macro_logits

def cmd_make_synth(out:str, n:int, seed:int):
    random.seed(seed)
    nodes=[]; edges=[]
    for i in range(n):
        ns, es = make_synth_sequence(i)
        nodes.extend(ns); edges.extend(es)
    with open(out, "w") as f:
        for nd in nodes:
            f.write(json.dumps({"type":"node","data":nd})+"\n")
        for ed in edges:
            f.write(json.dumps({"type":"edge","data":ed})+"\n")
    print(f"Wrote {len(nodes)} nodes and {len(edges)} edges to {out}")

def cmd_train(data_path:str, epochs:int, batch_size:int, lr:float, save_path:str, device:str):
    if torch is None:
        print("PyTorch not available in this environment.", file=sys.stderr); return
    ds = JsonlBJJ(data_path)
    if len(ds)==0:
        print("Dataset is empty.", file=sys.stderr); return
    in_dim = len(encode_node(ds.pairs[0][0])[0][0])
    model = TinyTransformer(in_dim=in_dim)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    for ep in range(1, epochs+1):
        model.train(); total_a=0; total_m=0; n=0
        for x, y_actor, y_macro in loader:
            x=x.to(dev); y_actor=y_actor.to(dev); y_macro=y_macro.to(dev)
            opt.zero_grad()
            a_logits, m_logits = model(x)
            loss = ce(a_logits, y_actor) + ce(m_logits, y_macro)
            loss.backward(); opt.step()
            total_a += (a_logits.argmax(1)==y_actor).sum().item()
            total_m += (m_logits.argmax(1)==y_macro).sum().item()
            n += x.size(0)
        print(f"Epoch {ep}: actor_acc={total_a/n:.3f} macro_acc={total_m/n:.3f}")
    torch.save({"model":model.state_dict(),"in_dim":in_dim}, save_path)
    print(f"Saved model to {save_path}")

def cmd_predict(node_path:str, model_path:str, device:str):
    if torch is None:
        print("PyTorch not available.", file=sys.stderr); return
    ckpt = torch.load(model_path, map_location="cpu")
    model = TinyTransformer(in_dim=ckpt["in_dim"]); model.load_state_dict(ckpt["model"]); model.eval()
    dev = torch.device(device if device else ("cpu")); model.to(dev)
    node = json.load(open(node_path))
    x_seq, macro = encode_node(node)
    x = torch.tensor([x_seq], dtype=torch.float32).to(dev)
    with torch.no_grad():
        a_logits, m_logits = model(x)
    actor = "A" if int(a_logits.argmax(1).item())==0 else "B"
    macro_idx = int(m_logits.argmax(1).item()); macro_pred = ONTO["MacroPositions"][macro_idx]
    out = {"pred_actor":actor,"pred_macro_position":macro_pred,"node_macro_input": macro}
    print(json.dumps(out, indent=2))

def main():
    p = argparse.ArgumentParser(description="Single-file BJJ ML agent")
    sub = p.add_subparsers(dest="cmd")
    p_make = sub.add_parser("make_synth"); p_make.add_argument("--out", default="synth.jsonl"); p_make.add_argument("--n", type=int, default=50); p_make.add_argument("--seed", type=int, default=7)
    p_train = sub.add_parser("train"); p_train.add_argument("--data", default="synth.jsonl"); p_train.add_argument("--epochs", type=int, default=5); p_train.add_argument("--batch", type=int, default=32); p_train.add_argument("--lr", type=float, default=3e-4); p_train.add_argument("--save", default="model.pt"); p_train.add_argument("--device", default="")
    p_pred = sub.add_parser("predict"); p_pred.add_argument("--node", required=True); p_pred.add_argument("--model", default="model.pt"); p_pred.add_argument("--device", default="")
    args = p.parse_args()

    if args.cmd=="make_synth":
        cmd_make_synth(args.out, args.n, args.seed)
    elif args.cmd=="train":
        cmd_train(args.data, args.epochs, args.batch, args.lr, args.save, args.device)
    elif args.cmd=="predict":
        cmd_predict(args.node, args.model, args.device)
    else:
        p.print_help()

if __name__=="__main__":
    main()

## BJJ Agent: Single-File Dataset, Model, Training, and Inference

This directory ships a self-contained ML pipeline for a Brazilian Jiu-Jitsu (BJJ) graph state agent implemented in a single script: `bjj_agent.py`. It includes:

- Synthetic data generator producing nodes and edges for simple transitions (Closed Guard → High Guard → Armbar)
- Encoder that converts a node’s structured fighter state into a fixed-length sequence of numeric features
- Tiny Transformer model with two heads: actor prediction (A/B) and macro-position classification
- Command-line interfaces to generate data, train a model, and run inference


## Contents

- `bjj_agent.py`: End-to-end pipeline (data generation, encoding, model, training, prediction)
- `data/ontology/enums.json`: Project-wide enumerations (not required by `bjj_agent.py`, which defines its own minimal ontology)
- `tests/`: Unit tests for other parts of the project (not required for this single-file pipeline)


## Prerequisites

- Python ≥ 3.9
- PyTorch CPU build (auto-installed in the instructions below if missing)
- NumPy < 2.0 when using PyTorch 2.1.0 CPU wheels compiled against NumPy 1.x

Why NumPy < 2? Some PyTorch wheels in the wild (e.g., 2.1.0) were built against NumPy 1.x and error at runtime with NumPy 2.x during data loading (DataLoader shuffling). Downgrading to `numpy<2` resolves this.


## Quickstart: End-to-End Run

Run the following from the repo root. Commands use absolute paths for clarity.

```bash
# (Optional) create an isolated environment
python -m venv .venv && source .venv/bin/activate || .venv\Scripts\activate

# Torch check/install (CPU)
python - <<'PY'
try:
    import torch; print('torch_ok', torch.__version__)
except Exception:
    print('installing_torch')
PY
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu

# Ensure NumPy is compatible with the installed torch version
pip install --quiet 'numpy<2'

# 1) Generate synthetic dataset
python /Users/iklo/JiuGraph/bjj_state_engine/bjj_agent.py make_synth \
  --out /Users/iklo/JiuGraph/synth.jsonl --n 100 --seed 7

# 2) Extract a single node for inference input
python - <<'PY'
import json
src='/Users/iklo/JiuGraph/synth.jsonl'; out='/Users/iklo/JiuGraph/node.json'
with open(src) as f:
    for line in f:
        rec=json.loads(line)
        if rec.get('type')=='node':
            with open(out,'w') as g: json.dump(rec['data'], g)
            print('wrote', out)
            break
PY

# 3) Train model
python /Users/iklo/JiuGraph/bjj_state_engine/bjj_agent.py train \
  --data /Users/iklo/JiuGraph/synth.jsonl --epochs 3 \
  --save /Users/iklo/JiuGraph/model.pt

# 4) Predict
python /Users/iklo/JiuGraph/bjj_state_engine/bjj_agent.py predict \
  --node /Users/iklo/JiuGraph/node.json --model /Users/iklo/JiuGraph/model.pt \
  > /Users/iklo/JiuGraph/prediction.json

# 5) Inspect results
python - <<'PY'
import json, os, collections
cnt=collections.Counter()
with open('/Users/iklo/JiuGraph/synth.jsonl') as f:
    for l in f:
        try:
            r=json.loads(l)
            cnt[r.get('type')]+=1
        except Exception:
            pass
print('counts', dict(cnt))
paths=['/Users/iklo/JiuGraph/synth.jsonl','/Users/iklo/JiuGraph/model.pt','/Users/iklo/JiuGraph/node.json','/Users/iklo/JiuGraph/prediction.json']
print('sizes', {p: os.path.getsize(p) for p in paths})
print('prediction', json.load(open('/Users/iklo/JiuGraph/prediction.json')))
PY
```

Expected outputs include:

- A message like `Wrote 300 nodes and 200 edges to synth.jsonl`
- Training logs per epoch: `Epoch X: actor_acc=... macro_acc=...`
- A final `Saved model to model.pt`
- `prediction.json` containing:

```json
{
  "pred_actor": "A",
  "pred_macro_position": "HIGH_GUARD",
  "node_macro_input": "CLOSED_GUARD"
}
```


## Data Model

### Ontology (minimal, in-script)

`bjj_agent.py` defines a compact ontology covering:

- Members: `RA, LA, RL, LL, TORSO, HEAD`
- Arm/Leg roles, contacts, structures, risks
- Whole-body postures/orientations
- A small set of interlocks and actions
- Macro positions: `CLOSED_GUARD`, `OPEN_GUARD`, `HIGH_GUARD`, `HALF_GUARD`, `SIDE_CONTROL`, `MOUNT`, `BACK_CONTROL`, `ARM_BAR`, `TRIANGLE`, `KNEE_CUT_PASS`

### Synthetic Sequences

`make_synth_sequence(i)` creates a 3-node sequence with 2 edges:

- n0: CLOSED_GUARD → n1: HIGH_GUARD → n2: ARM_BAR
- Edges encode deltas (who acted, what changed) and a textual label

### JSONL Format

The synthetic dataset is stored as JSON Lines (`.jsonl`) with two record types:

```json
{"type":"node","data": { ... node fields ... }}
{"type":"edge","data": { ... edge fields ... }}
```

`node.data` includes:

- `node_id`, `position_family`, `view`, `timestamp`
- `fighters` with keys `A` and `B`, each containing `whole_state`, `members_position`, `members_possibilities`, and `members_blocked`
- `interlocks_used`: array
- `labels`: at least `macro_position`

`edge.data` includes:

- `edge_id`, `from_node`, `to_node`, `actor`
- `deltas`: structured description of changes
- `interlocks_add`, `interlocks_del`
- textual `edge_label` and basic `quality`


## Encoder

Inputs are sequences of 12 elements representing both fighters’ anatomy in a fixed order:

`[A.RA, A.LA, A.RL, A.LL, A.TORSO, A.HEAD, B.RA, B.LA, B.RL, B.LL, B.TORSO, B.HEAD]`

Each element is a one-hot concatenation of relevant categorical features (e.g., ArmRoles + ArmContacts for arms). To ensure a single, stable input shape for the Transformer, we pad all member encodings to the maximum length among member types (arms, legs, torso, head). This guarantees a rectangular tensor for batching and avoids shape-mismatch errors.


## Dataset Construction for Training

- We load all nodes/edges from `synth.jsonl`.
- For every edge with both endpoints present, we create a training pair `(from_node, to_node, edge)`.
- Input `x` is the encoded sequence for `from_node`.
- Labels are:
  - `actor`: 0 if edge.actor == 'A', 1 if 'B'
  - `macro_position`: index for the `from_node` macro position


## Model

`TinyTransformer(in_dim, d_model=128, nhead=8, nlayers=2)`:

- Linear projection from `in_dim` to `d_model`
- `nn.TransformerEncoder` with `nlayers` and `nhead`
- Mean pooling over the sequence dimension
- Two classification heads:
  - `actor_head`: 2 classes (A/B)
  - `macro_head`: number of macro positions

Loss is the sum of two cross-entropy losses (one per head). We use AdamW with a modest learning rate. Device selection prefers CUDA when available; otherwise CPU.


## Command Reference

```bash
# Generate synthetic data
python bjj_state_engine/bjj_agent.py make_synth --out synth.jsonl --n 100 --seed 7

# Train
python bjj_state_engine/bjj_agent.py train --data synth.jsonl --epochs 3 --save model.pt

# Predict
python bjj_state_engine/bjj_agent.py predict --node node.json --model model.pt > prediction.json
```

Flags:

- **make_synth**: `--out`, `--n` (sequences), `--seed`
- **train**: `--data`, `--epochs`, `--batch` (default 32), `--lr` (default 3e-4), `--save`, `--device` (e.g., `cpu`, `cuda`)
- **predict**: `--node`, `--model`, `--device`


## Design Decisions

- **Single-file pipeline**: Easy to execute, demo-friendly, minimal external coupling
- **Minimal ontology**: Sufficient to exercise encoding and modeling end-to-end without full project complexity
- **Uniform member vector length via padding**: Prevents shape mismatch when mixing arms/legs/torso/head encodings
- **Tiny Transformer**: Reasonable sequence modeling capacity with simple mean pooling; fast on CPU
- **JSONL storage**: Streamable, append-friendly format; explicit `type` field for nodes/edges
- **Deterministic synthesis**: `--seed` controls randomness for reproducibility
- **CPU-first**: Works without CUDA; automatically selects CUDA if available during training/prediction


## Troubleshooting

- **PyTorch not installed**: Install CPU build `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- **RuntimeError: Numpy is not available / NumPy 2.x warning**: Install a NumPy 1.x release compatible with your torch wheel: `pip install 'numpy<2'`
- **File not found**: Use absolute paths as shown above; verify working directory
- **Dataset empty**: Regenerate with `--n 100` (or higher); ensure generation completed
- **Shape mismatches**: The encoder pads member vectors to a fixed length; ensure you are using the updated `bjj_agent.py`


## Acceptance Criteria (for local validation)

- Data generation prints counts and produces at least 200 nodes and 100 edges
- `node.json` contains `fighters` with keys `A` and `B`, and `labels.macro_position`
- Training runs (3+ epochs) and saves `model.pt`
- Prediction prints/outputs JSON with `pred_actor ∈ {A,B}` and `pred_macro_position ∈ ONTO["MacroPositions"]`


## Example Outputs

```
Wrote 300 nodes and 200 edges to synth.jsonl
Epoch 1: actor_acc=1.000 macro_acc=0.48
Epoch 2: actor_acc=1.000 macro_acc=0.53
Epoch 3: actor_acc=1.000 macro_acc=0.59
Saved model to model.pt
```

```json
{"pred_actor":"A","pred_macro_position":"HIGH_GUARD","node_macro_input":"CLOSED_GUARD"}
```


## Notes

- This README focuses on the single-file pipeline in `bjj_agent.py`. The rest of the repository contains a richer engine and tests that are orthogonal to this demo script.

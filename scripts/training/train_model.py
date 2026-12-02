"""
Rule: train  (FlatHeteroGNN — all assemblies)
==============================================

Flat heterogeneous GNN that jointly processes B-Rep faces and assembly parts
in a single network pass — no nested/hierarchical structure.

Graph schema per assembly
--------------------------
  Nodes
    'face'  (n_total_faces, 103)  – B-Rep face features (shape-index histogram)
    'part'  (n_parts,       12)   – pose-invariant part properties

  Edges
    ('face', 'adj',        'face')  – B-Rep face adjacency       (12-dim attr)
    ('face', 'belongs_to', 'part')  – face → owning part         (no attr)
    ('part', 'contains',   'face')  – part → its faces           (no attr)
    ('part', 'contact',    'part')  – assembly contact graph     (1-dim attr)

Training
--------
  One assembly can be held out as a validation set (val_assembly in config.yaml).
  StandardScaler is fitted on the training assemblies only.
  Epoch-by-epoch loss and balanced accuracy are logged for both splits.

Outputs
-------
    complete_checkpoint.pth
    training_history.csv
    training_curve.png
    label_encoder.pkl
"""
import os, sys, json, pickle, copy, zlib
from pathlib import Path
sys.path.insert(0, str(Path(snakemake.scriptdir).parents[1] / "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless backend — no display needed
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch_geometric.data import Batch, Data, HeteroData

from gnn_models import FlatHeteroGNN, AssemblyGNN, PartEncoder, FocalLoss
from features import (FEATURE_VERSION, part_features, part_in_dim, edge_features,
                      check_version)
from part_batching import split_parts, sampling_weights
from design_families import GROUP_FAMILIES, group_units

# Stream progress live even under nohup (line-buffered stdout).
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# Line-buffer stdout so progress ([train]/[fold] lines) streams live even when
# redirected to a file under nohup, instead of being withheld until the process ends.
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# ── Parameters from Snakemake ────────────────────────────────────────────────
ASSEMBLIES      = snakemake.params.assemblies
ASSEMBLIES_DIR  = Path(snakemake.params.assemblies_dir)
MODEL_DIR       = Path(snakemake.params.model_dir)
EPOCHS          = int(os.environ.get("EPOCHS", snakemake.params.epochs))  # env override
LOAO_CV         = bool(snakemake.params.loao_cv) # True → leave-one-assembly-out CV
# Train/Val/Test split (used when loao_cv is False)
VAL_FRAC        = float(snakemake.params.val_frac)
TEST_FRAC       = float(snakemake.params.test_frac)
SPLIT_SEED      = int(os.environ.get("SPLIT_SEED", snakemake.params.split_seed))  # env override
VAL_ASSEMBLIES  = list(snakemake.params.val_assemblies)   # explicit override
TEST_ASSEMBLIES = list(snakemake.params.test_assemblies)  # explicit override

OUT_CHECKPOINT = snakemake.output.checkpoint
OUT_HISTORY    = snakemake.output.history
OUT_ENCODER    = snakemake.output.encoder
OUT_CVMETRICS  = snakemake.output.cv_metrics
OUT_CLASSWISE  = snakemake.output.classwise
OUT_CONFUSION  = snakemake.output.confusion
OUT_PERASM     = snakemake.output.per_asm
# Raw held-out predictions (not a declared Snakemake output) → lets any confusion
# matrix / metric be regenerated later without re-training.
OUT_PREDS      = str(MODEL_DIR / "held_out_predictions.csv")
# Train/val curves over epochs (per CV fold), for diagnostics + archiving.
OUT_CURVES     = str(MODEL_DIR / "training_curves.png")
OUT_CVHIST     = str(MODEL_DIR / "cv_training_history.csv")

# ── Hyperparameters ───────────────────────────────────────────────────────────
with open(Path("config/hyperparameters.json")) as f:
    hp = json.load(f)

hp_flat     = hp["flat_hetero"]
hp_aug      = hp.get("augmentation", {})
NUM_CLASSES = hp["training"]["num_classes"]
CLASSES     = hp["training"]["labels"]

LR           = float(os.environ.get("LR",           hp_flat["learning_rate"]))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", hp_flat["weight_decay"]))
# NO_SCHEDULER=1 → constant learning rate (the UV-Net comparison protocol has no
# scheduler; our own runs decay by LR_GAMMA every STEP_SIZE epochs).
NO_SCHEDULER = os.environ.get("NO_SCHEDULER", "0") == "1"
LR_GAMMA     = hp_flat["gamma"]
STEP_SIZE    = hp_flat["step_size"]

# ── Loss configuration (env overrides the JSON defaults, so the imbalance-aware
#    losses can be A/B-tested as clean ablations: USE_CLASS_WEIGHTS=1 / USE_FOCAL=1).
#    Default: plain (unweighted) cross-entropy. ─────────────────────────────────
USE_FOCAL         = os.environ.get(
    "USE_FOCAL",         str(int(bool(hp_flat.get("use_focal", False))))) == "1"
USE_CLASS_WEIGHTS = os.environ.get(
    "USE_CLASS_WEIGHTS", str(int(bool(hp_flat.get("use_class_weights", False))))) == "1"
FOCAL_GAMMA       = float(os.environ.get("FOCAL_GAMMA", hp_flat.get("focal_gamma", 2.0)))
# Class-weight scheme: 'inv' = full inverse-frequency (aggressive, ratio ~12x);
# 'sqrt' = sqrt inverse-frequency (milder, ratio ~3.5x, mean≈1).
WEIGHT_SCHEME     = os.environ.get("WEIGHT_SCHEME", "inv").lower()

AUG_ENABLED       = os.environ.get(
    "AUGMENT", str(int(bool(hp_aug.get("enabled", False))))) == "1"
AUG_FEAT_MASK_P   = float(os.environ.get("AUG_FEAT_MASK_P", hp_aug.get("feat_mask_prob", 0.0)))
AUG_SUBGRAPH_KEEP = float(os.environ.get("AUG_SUBGRAPH_KEEP", hp_aug.get("subgraph_keep_ratio", 1.0)))
# The same two augmentations on the FACE side (the 103-dim face features were
# previously untouched by any augmentation, although they are the richer source).
# Both default to OFF, so AUGMENT=1 alone reproduces the earlier behaviour
# exactly; they have to be switched on explicitly.
AUG_FACE_MASK_P   = float(os.environ.get("AUG_FACE_MASK_P", hp_aug.get("face_mask_prob", 0.0)))
AUG_FACE_KEEP     = float(os.environ.get("AUG_FACE_KEEP",   hp_aug.get("face_keep_ratio", 1.0)))
# DropEdge (Rong et al., ICLR 2020): drop a fraction of the FACE-adjacency edges
# anew in every epoch — a data augmenter and a message-passing reducer. Applied to
# undirected pairs (both directions share one decision); self-loops are kept. The
# sparse contact relation (mean degree 3.26) is deliberately left untouched.
DROPEDGE = float(os.environ.get("DROPEDGE", "0.0"))

# ── Face-feature experiment toggles (env-controlled) ──────────────────────────
# Used to A/B-test whether the B-Rep face branch actually contributes.
#   NORMALIZE_FACES=1  → StandardScaler the 103-dim face features (fitted on TRAIN
#                        faces only, like the part scaler). ON by default (part of
#                        the baseline, for consistency with the part features).
#                        Set NORMALIZE_FACES=0 to use raw face features (an
#                        ablation showed the effect is not significant, since the
#                        features are already bounded by construction).
#   ABLATE_FACES=1     → zero out all face features (face branch carries no
#                        per-face signal) → isolates the faces' contribution.
#   EXPERIMENT_TAG=xyz → also archive this run's metrics under
#                        output/experiments/xyz/ so runs don't overwrite.
NORMALIZE_FACES = os.environ.get("NORMALIZE_FACES", "1") == "1"   # default ON (baseline)
ABLATE_FACES    = os.environ.get("ABLATE_FACES",    "0") == "1"
EXPERIMENT_TAG  = os.environ.get("EXPERIMENT_TAG",  "").strip()

# Explicit face→part readout (mean+max pooling before the classifier). Default
# comes from hyperparameters.json (flat_hetero.face_readout); env overrides it so
# it can be A/B-tested as a clean ablation (FACE_READOUT=1) against the baseline.
FACE_READOUT = os.environ.get(
    "FACE_READOUT", str(int(bool(hp_flat.get("face_readout", False))))) == "1"
# How the face→part readout aggregates + fuses: 'concat' | 'mlp' | 'attn'.
READOUT_MODE = os.environ.get("READOUT_MODE", hp_flat.get("readout_mode", "concat")).lower()
# READOUT_BYPASS=1 → readout pools the pre-message-passing (encoder-output) faces,
# i.e. a direct path past the attention (un-smoothed per-face geometry).
READOUT_BYPASS = os.environ.get(
    "READOUT_BYPASS", str(int(bool(hp_flat.get("readout_bypass_attn", False))))) == "1"
# RAW_SKIP=1 → also concat mean+max of the RAW face features (2*103=206-dim) to the
# readout before the classifier head (direct path to the hand-crafted geometry).
RAW_SKIP = os.environ.get(
    "RAW_SKIP", str(int(bool(hp_flat.get("raw_skip", False))))) == "1"
# TOPO_FEATURES=1 → append 3 topology features to each part [log1p(n_faces),
# log1p(n_edges), contact_degree] (the GBDT probe gained +0.03 from these).
TOPO_FEATURES = os.environ.get("TOPO_FEATURES", "0") == "1"
N_TOPO        = 3
# Label smoothing in the cross-entropy (0.0 = off) — counters the overconfidence
# that makes the validation loss rise while train loss → 0.
LABEL_SMOOTHING = float(os.environ.get("LABEL_SMOOTHING", "0.0"))
# NO_CONTACT=1 → drop the part-contact edges (relation ablation) to isolate the
# contribution of the assembly contact graph — the core-contribution test.
NO_CONTACT = os.environ.get("NO_CONTACT", "0") == "1"
# SPLIT_MODEL=1 → use the decoupled AssemblyGNN (pretrainable PartEncoder + gated
# contact head) instead of FlatHeteroGNN. PRETRAINED_ENCODER=<path> loads encoder
# weights; FREEZE_ENCODER=1 keeps them fixed (stage-1 fine-tuning).
SPLIT_MODEL        = os.environ.get("SPLIT_MODEL", "0") == "1"
# How the contact message is combined with the part embedding in AssemblyGNN:
# 'gate' (default), 'concat' (no gate, classifier sees 2*hidden), 'add', 'replace'.
CONTACT_MODE       = os.environ.get("CONTACT_MODE", "gate").strip().lower()
# Contact bottleneck width for concat mode (0 = full hidden_dim). Small k limits
# the contact's capacity → capacity sweep for the contact-shortcut hypothesis.
CONTACT_DIM        = int(os.environ.get("CONTACT_DIM", "0"))
# PART_SCALARS=size,contact → per-part scalar descriptors fused LATE (concatenated
# before the classifier, split model only). No message passing, and the encoder
# input is unchanged, so a pretrained encoder still loads.
#   size    : log1p(n_faces)
#   contact : log1p(degree), degree / max degree in the assembly,
#             mean and max log1p(n_faces) of the contact neighbours
# READOUT_MIN=1 → the readout also min-pools the face embeddings
# ([part | mean | max | min], 4*hidden instead of 3*hidden). Split model: the
# PartEncoder readout; the readout has no parameters, so a pretrained encoder still
# loads, only the projection after it is wider. Flat model: needs FACE_READOUT=1 and
# READOUT_MODE=concat; the classifier input is wider.
READOUT_MIN = os.environ.get("READOUT_MIN", "0") == "1"
assert not READOUT_MIN or SPLIT_MODEL or (FACE_READOUT and READOUT_MODE == "concat"), \
    "READOUT_MIN=1 needs SPLIT_MODEL=1, or FACE_READOUT=1 with READOUT_MODE=concat"
# HEAD = what maps the encoder output to the logits (split model only, see
# gnn_models.AssemblyGNN): mlp (default: readout -> proj -> 2-layer MLP),
# linear (readout -> one Linear), gnn (no readout; a final GATConv face->part with
# num_classes outputs + root weight). linear/gnn need NO_CONTACT=1, no PART_SCALARS.
HEAD = os.environ.get("HEAD", "mlp").strip().lower()
if HEAD not in ("mlp", "linear", "gnn"):
    raise SystemExit(f"HEAD must be mlp, linear or gnn, not {HEAD!r}")
if HEAD != "mlp" and not SPLIT_MODEL:
    raise SystemExit("HEAD=linear/gnn needs SPLIT_MODEL=1")
# PART_SKIP (HEAD=mlp, split model): one more input directly before the classifier,
# past the projection: cls input [h | s].
#   hp (or 1) : s = h_p, the part node after the message passing
#   xp        : s = part_enc(x_p), the encoded raw part features (no message passing)
#   0 / none  : off (default)
PART_SKIP = {"0": "none", "": "none", "1": "hp"}.get(
    os.environ.get("PART_SKIP", "0").strip().lower(),
    os.environ.get("PART_SKIP", "0").strip().lower())
if PART_SKIP not in ("none", "hp", "xp"):
    raise SystemExit(f"PART_SKIP must be 0/none, 1/hp or xp, not {PART_SKIP!r}")
if PART_SKIP != "none" and (HEAD != "mlp" or not SPLIT_MODEL):
    raise SystemExit("PART_SKIP needs SPLIT_MODEL=1 and HEAD=mlp")
PART_SCALARS = {s.strip() for s in os.environ.get("PART_SCALARS", "").split(",") if s.strip()}
assert PART_SCALARS <= {"size", "contact"}, f"unknown PART_SCALARS {PART_SCALARS}"
N_SCALARS    = (1 if "size" in PART_SCALARS else 0) + (4 if "contact" in PART_SCALARS else 0)
if HEAD != "mlp" and (not NO_CONTACT or PART_SCALARS):
    raise SystemExit(f"HEAD={HEAD} is only defined with NO_CONTACT=1 and without PART_SCALARS")
# CONTACT_REWIRE=1 → replace the contact edges by a degree-preserving random
# rewiring WITHIN each assembly (double-edge swaps). Degrees, edge count and the
# attribute distribution are unchanged; only WHICH parts touch is destroyed. If the
# score does not move, the contact penalty is capacity/memorisation, not the relation.
CONTACT_REWIRE  = os.environ.get("CONTACT_REWIRE", "0") == "1"
# CONTACT_NO_ATTR=1 → drop the (94 % constant) contact edge attribute, so the
# contact GATConv runs with edge_dim=None.
CONTACT_NO_ATTR = os.environ.get("CONTACT_NO_ATTR", "0") == "1"
# PARAM_GRAPH_FILE → which part graph to load from processed/. The default
# param_graph.pt (use_contacts: false) has no contact edges; param_graph_contact.pt
# is the same graph plus the contact edges (scripts/preprocessing/add_contact_edges.py).
PARAM_GRAPH_FILE = os.environ.get("PARAM_GRAPH_FILE", "param_graph.pt")
# Experiment 26.11.2026: alternative face graphs, e.g. brep_graphs_mask.pt (trimmed grid
# points masked). Default = the graphs of all reported runs.
BREP_FILE = os.environ.get("BREP_FILE", "brep_graphs.pt")
# PART_POSITION=1 → keep gx/gy/gz (CoG in the assembly frame) in the part input.
# Off by default since feature version 2: they are not pose-invariant, are 0 in
# TMCAD, and a graph-free probe showed no loss without them (features.py).
# A pretrained encoder must then have been pretrained with --part-position.
PART_POSITION   = os.environ.get("PART_POSITION", "0") == "1"
# PART_BATCH=N → train on minibatches of N single parts drawn across all training
# assemblies instead of one whole assembly per step (part_batching.py). Only valid
# without contact edges, where parts do not interact anyway. PART_WEIGHT selects
# how parts are drawn: none (each once per epoch), class (class-balanced) or
# dedup (every distinct geometry equally often). Evaluation is unchanged.
PART_BATCH  = int(os.environ.get("PART_BATCH", "0"))
PART_WEIGHT = os.environ.get("PART_WEIGHT", "none").strip().lower()
if PART_BATCH:
    if not NO_CONTACT:
        raise SystemExit("PART_BATCH needs NO_CONTACT=1 (parts must not interact)")
    if AUG_ENABLED:
        raise SystemExit("PART_BATCH is not combined with AUGMENT (part DropNode is "
                         "meaningless on single parts)")
    if PART_WEIGHT not in {"none", "class", "dedup"}:
        raise SystemExit(f"PART_WEIGHT must be none, class or dedup, not {PART_WEIGHT!r}")
PRETRAINED_ENCODER = os.environ.get("PRETRAINED_ENCODER", "").strip()
FREEZE_ENCODER     = os.environ.get("FREEZE_ENCODER", "0") == "1"
# Gradual unfreezing: keep the encoder frozen for the first FREEZE_WARMUP epochs
# (train only the fresh head), then unfreeze and fine-tune end-to-end with the
# encoder on a smaller LR (LR * ENCODER_LR_MULT). 0 = disabled.
FREEZE_WARMUP      = int(os.environ.get("FREEZE_WARMUP", "0"))
ENCODER_LR_MULT    = float(os.environ.get("ENCODER_LR_MULT", "0.1"))

# Evaluation mode selector. CV_FOLDS >= 2 → grouped k-fold CV (overrides loao_cv);
# else loao_cv → LOAO (k = n_assemblies); else single Train/Val/Test split.
CV_FOLDS = int(os.environ.get("CV_FOLDS", "0"))

# FINAL_MODEL=1 → after the CV folds, train one more model on ALL assemblies and
# save it as the deployment checkpoint. OFF by default: it costs a sixth of the
# run time and enters NO reported number (every metric comes from the fold models
# on their held-out folds). Only turn it on when a deployable model is wanted.
# With it off, the Snakemake outputs are still written, but as placeholders that
# say so — see save_placeholder_artifacts().
FINAL_MODEL = os.environ.get("FINAL_MODEL", "0") == "1"

# Nested CV: per outer fold, hold out an INNER validation split from the training
# assemblies (no leakage, never the test fold) and keep the best-val model
# (early-stopping equivalent). Lets model selection avoid touching the test set.
NESTED_CV      = os.environ.get("NESTED_CV", "0") == "1"
INNER_VAL_FRAC = float(os.environ.get("INNER_VAL_FRAC", "0.15"))

# Capacity knobs (env overrides the JSON defaults) → for the capacity sweep, e.g.
# HEADS=2 / HIDDEN_DIM=32 / N_LAYERS=2 / DROPOUT=0.3. Fixed across a sweep so only
# the swept dimension changes.
HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", hp_flat["hidden_dim"]))
HEADS      = int(os.environ.get("HEADS",      hp_flat["heads"]))
N_LAYERS   = int(os.environ.get("N_LAYERS",   hp_flat["n_layers"]))
DROPOUT    = float(os.environ.get("DROPOUT",  hp_flat["dropout"]))

# DEVICE=cpu|mps|cuda overrides the automatic choice. Part batches (PART_BATCH)
# collate many tiny graphs per step, which is cheap on the CPU but slow on MPS.
device = os.environ.get("DEVICE", "").strip() or (
         "cuda" if torch.cuda.is_available() else
         "mps"  if torch.backends.mps.is_available() else "cpu")
print(f"[train] device: {device}")
# Reproducible model init + epoch shuffling per SPLIT_SEED (for seed-robustness runs)
torch.manual_seed(SPLIT_SEED)
np.random.seed(SPLIT_SEED)
print(f"[train] face features: normalize={NORMALIZE_FACES}  ablate={ABLATE_FACES}  "
      f"readout={FACE_READOUT}({READOUT_MODE})"
      + (f"  experiment_tag={EXPERIMENT_TAG}" if EXPERIMENT_TAG else ""))
print(f"[train] capacity: hidden_dim={HIDDEN_DIM}  heads={HEADS}  "
      f"n_layers={N_LAYERS}  dropout={DROPOUT}")

# ── Weights & Biases (opt-in via USE_WANDB=1; WANDB_MODE=offline for nohup) ────
USE_WANDB = os.environ.get("USE_WANDB", "0") == "1"
if USE_WANDB:
    import wandb
    wandb.init(project="robot-classifier",
               name=EXPERIMENT_TAG or "run",
               config={
                   "face_readout": FACE_READOUT, "readout_mode": READOUT_MODE,
                   "heads": HEADS, "n_layers": N_LAYERS, "hidden_dim": HIDDEN_DIM,
                   "dropout": DROPOUT,
                   "use_focal": USE_FOCAL, "use_class_weights": USE_CLASS_WEIGHTS,
                   "weight_scheme": WEIGHT_SCHEME, "label_smoothing": LABEL_SMOOTHING,
                   "normalize_faces": NORMALIZE_FACES, "topo_features": TOPO_FEATURES,
                   "no_contact": NO_CONTACT, "nested_cv": NESTED_CV,
                   "cv_folds": CV_FOLDS, "epochs": EPOCHS, "split_seed": SPLIT_SEED,
               })

# ── Label encoder ─────────────────────────────────────────────────────────────
le = LabelEncoder()
le.fit(CLASSES)

# ── Load all processed assemblies ────────────────────────────────────────────
def _processed(assembly, filename):
    return ASSEMBLIES_DIR / assembly / "processed" / filename

raw_data = {}
for name in ASSEMBLIES:
    param  = torch.load(_processed(name, PARAM_GRAPH_FILE), map_location="cpu",
                        weights_only=False)
    brep   = torch.load(_processed(name, BREP_FILE),  map_location="cpu",
                        weights_only=False)
    labels = torch.load(_processed(name, "labels.pt"),       map_location="cpu",
                        weights_only=False)
    check_version(getattr(param, "feature_version", None), f"{name}/{PARAM_GRAPH_FILE}")
    if not getattr(param, "has_contacts", True) and (
            not NO_CONTACT or "contact" in PART_SCALARS or TOPO_FEATURES or CONTACT_REWIRE):
        raise SystemExit(f"{name}/{PARAM_GRAPH_FILE} was built without contacts (use_contacts: "
                         f"false) — run with NO_CONTACT=1 and without contact-based options "
                         f"(PART_SCALARS=contact, TOPO_FEATURES, CONTACT_REWIRE), or with "
                         f"PARAM_GRAPH_FILE=param_graph_contact.pt.")
    check_version(getattr(next(iter(brep.values())), "feature_version", None),
                  f"{name}/{BREP_FILE}")
    raw_data[name] = {"param": param, "brep": brep, "labels": labels}
    print(f"  loaded {name}: {labels.shape[0]} parts")

_EMPTY_FACE = Data(
    x          = torch.zeros((1, hp_flat["face_in_dim"])),
    edge_index = torch.zeros((2, 0), dtype=torch.long),
    edge_attr  = torch.zeros((0, hp_flat["face_edge_dim"])),
)


# ── HeteroData builder ────────────────────────────────────────────────────────
def _part_x(name: str) -> np.ndarray:
    """Part feature matrix (n_parts, part_in_dim) via features.part_features()
    (log1p on sizes, gx/gy/gz only with PART_POSITION) — with 3 topology features
    appended when TOPO_FEATURES is set: [log1p(n_faces), log1p(n_edges), contact_degree]."""
    d = raw_data[name]
    x = part_features(d["param"].x.numpy(), PART_POSITION)
    if not TOPO_FEATURES:
        return x
    n = x.shape[0]
    n_faces = np.array([d["brep"].get(i, _EMPTY_FACE).num_nodes for i in range(n)], dtype=np.float32)
    n_edges = np.array([d["brep"].get(i, _EMPTY_FACE).edge_index.shape[1] for i in range(n)], dtype=np.float32)
    ei = d["param"].edge_index.numpy()
    deg = (np.bincount(ei[0], minlength=n).astype(np.float32) if ei.size else np.zeros(n, np.float32))
    topo = np.stack([np.log1p(n_faces), np.log1p(n_edges), deg], axis=1)
    return np.concatenate([x, topo], axis=1).astype(np.float32)


def _part_scalars(name: str) -> np.ndarray:
    """Late-fusion part scalars (n_parts, N_SCALARS), see PART_SCALARS."""
    d = raw_data[name]
    n = d["labels"].shape[0]
    n_faces = np.array([d["brep"].get(i, _EMPTY_FACE).num_nodes for i in range(n)], dtype=np.float32)
    lf = np.log1p(n_faces)
    cols = []
    if "size" in PART_SCALARS:
        cols.append(lf)
    if "contact" in PART_SCALARS:
        # Undirected neighbour sets → correct degree for directed or symmetric storage.
        nbrs = [set() for _ in range(n)]
        for a, b in d["param"].edge_index.numpy().T.tolist():
            if a != b:
                nbrs[a].add(b); nbrs[b].add(a)
        deg = np.array([len(s) for s in nbrs], dtype=np.float32)
        rel = deg / deg.max() if deg.max() > 0 else np.zeros(n, np.float32)
        nb_mean = np.array([lf[list(s)].mean() if s else 0.0 for s in nbrs], dtype=np.float32)
        nb_max  = np.array([lf[list(s)].max()  if s else 0.0 for s in nbrs], dtype=np.float32)
        cols += [np.log1p(deg), rel, nb_mean, nb_max]
    return np.stack(cols, axis=1).astype(np.float32) if cols else np.zeros((n, 0), np.float32)


def _rewire_contacts(edge_index: torch.Tensor, seed: int) -> torch.Tensor:
    """Degree-preserving random rewiring of one assembly's contact edges.

    Double-edge swaps on the unique undirected pairs: (a,b),(c,d) → (a,d),(c,b),
    rejecting self-loops and duplicates. Every part keeps its degree; the pairing
    is randomised. Returns a symmetric edge_index like the original storage.
    """
    pairs = sorted({(min(a, b), max(a, b))
                    for a, b in edge_index.numpy().T.tolist() if a != b})
    if len(pairs) < 2:
        return edge_index
    rng, L, S = np.random.default_rng(seed), list(pairs), set(pairs)
    for _ in range(10 * len(L)):
        i, j = (int(x) for x in rng.integers(0, len(L), 2))
        if i == j:
            continue
        (a, b), (c, d) = L[i], L[j]
        if rng.random() < 0.5:
            c, d = d, c
        if a == d or c == b:
            continue
        na, nb = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if na in S or nb in S:
            continue
        S.discard(L[i]); S.discard(L[j]); S.add(na); S.add(nb)
        L[i], L[j] = na, nb
    und = torch.tensor(np.array(L).T, dtype=torch.long)
    return torch.cat([und, und.flip(0)], dim=1)


def _part_feats(name: str) -> np.ndarray:
    """Part features followed by the late-fusion scalars (one scaler for both;
    StandardScaler is column-wise, so this equals two separate scalers)."""
    return np.concatenate([_part_x(name), _part_scalars(name)], axis=1)


class BrepScalers:
    """Train-fold scalers for the B-Rep side: `face` for the 103-dim face nodes
    (None when NORMALIZE_FACES is off or faces are ablated) and `edge` for the
    log1p-transformed face-adjacency edges (features.edge_features). The edges were
    fed raw before feature version 2; they are now always standardised."""
    def __init__(self, face=None, edge=None):
        self.face, self.edge = face, edge


def build_hetero_data(name: str, scaler: StandardScaler, dev: str,
                      face_scaler: BrepScalers = None) -> HeteroData:
    """
    Combine brep_graphs + param_graph for one assembly into a single HeteroData.

    Face nodes from all parts are concatenated into one tensor; their indices
    are offset accordingly so face-adjacency and face↔part edges stay valid.

    Face features are (a) zeroed when ABLATE_FACES is set (ablation: the face
    branch carries no per-face signal), else (b) standardised with `face_scaler.face`
    when NORMALIZE_FACES is set (Fix A). Otherwise they are used raw (legacy).
    Edge features are log1p-transformed and standardised with `face_scaler.edge`.
    """
    d = raw_data[name]
    n_parts = d["labels"].shape[0]

    x_all  = scaler.transform(_part_feats(name)).astype(np.float32)
    n_px   = x_all.shape[1] - N_SCALARS
    x_part = torch.tensor(x_all[:, :n_px])

    face_xs, face_eis, face_eas = [], [], []
    f2p_src, f2p_dst = [], []
    offset = 0

    for i in range(n_parts):
        g = d["brep"].get(i, _EMPTY_FACE)
        n_f = g.num_nodes
        face_xs.append(g.x)

        if g.edge_index.shape[1] > 0:
            face_eis.append(g.edge_index + offset)
            face_eas.append(g.edge_attr)

        f2p_src.extend(range(offset, offset + n_f))
        f2p_dst.extend([i] * n_f)
        offset += n_f

    face_x  = torch.cat(face_xs, dim=0)
    # Ablation takes precedence over normalisation (zeros must stay zeros).
    if ABLATE_FACES:
        face_x = torch.zeros_like(face_x)
    elif face_scaler is not None and face_scaler.face is not None and face_x.shape[0] > 0:
        face_x = torch.tensor(
            face_scaler.face.transform(face_x.numpy()).astype(np.float32))
    face_ei = (torch.cat(face_eis, dim=1)
               if face_eis else torch.zeros((2, 0), dtype=torch.long))
    face_ea = (torch.cat(face_eas, dim=0)
               if face_eas else torch.zeros((0, hp_flat["face_edge_dim"])))
    if face_ea.shape[0] > 0:
        ea = edge_features(face_ea.numpy())
        if face_scaler is not None and face_scaler.edge is not None:
            ea = face_scaler.edge.transform(ea)
        face_ea = torch.tensor(ea.astype(np.float32))

    f2p = torch.tensor([f2p_src, f2p_dst], dtype=torch.long)
    p2f = torch.tensor([f2p_dst, f2p_src], dtype=torch.long)

    data = HeteroData()
    data["face"].x = face_x.to(dev)
    data["part"].x = x_part.to(dev)
    data["part"].y = d["labels"].to(dev)
    if N_SCALARS:
        data["part"].s = torch.tensor(x_all[:, n_px:]).to(dev)

    data[("face", "adj",        "face")].edge_index = face_ei.to(dev)
    data[("face", "adj",        "face")].edge_attr  = face_ea.to(dev)
    data[("face", "belongs_to", "part")].edge_index = f2p.to(dev)
    data[("part", "contains",   "face")].edge_index = p2f.to(dev)
    if NO_CONTACT:
        # Relation ablation: drop the part-contact edges (same model, no contact
        # information) to isolate the contribution of the assembly contact graph.
        c_ei = torch.zeros((2, 0), dtype=torch.long)
        c_ea = torch.zeros((0, d["param"].edge_attr.shape[1] if d["param"].edge_attr.ndim == 2 else 1))
    else:
        c_ei, c_ea = d["param"].edge_index, d["param"].edge_attr
        if CONTACT_REWIRE:
            # Same seed per assembly across epochs → one fixed random contact graph.
            # crc32, not hash(): Python's hash is salted per process, so hash()
            # would make the rewiring irreproducible across runs.
            # the folder Dummy-Robot was renamed after the runs, keep the crc32 of its former name
            crc = 3971771767 if name == "Dummy-Robot" else zlib.crc32(name.encode())
            c_ei = _rewire_contacts(c_ei, SPLIT_SEED + crc % 10_000)
            # Reuse the original attribute values (same marginal distribution);
            # tile if the swap produced a different edge count.
            reps = int(np.ceil(c_ei.shape[1] / max(c_ea.shape[0], 1)))
            c_ea = c_ea.repeat(reps, 1)[:c_ei.shape[1]] if c_ea.numel() else c_ea
    data[("part", "contact",    "part")].edge_index = c_ei.to(dev)
    if not CONTACT_NO_ATTR:
        data[("part", "contact",    "part")].edge_attr  = c_ea.to(dev)

    return data


# ── Data augmentation ────────────────────────────────────────────────────────
def _tensor_view(data: HeteroData) -> HeteroData:
    """New HeteroData REFERENCING the same tensors (no data is copied).

    The augmentations replace individual tensors on the copy; everything they do
    not touch stays shared with the original. copy.deepcopy() used to be used here,
    which duplicated the whole face feature matrix on every training step and made
    an augmented run roughly thirty times slower than an unaugmented one.
    """
    out = HeteroData()
    out["face"].x = data["face"].x
    out["part"].x = data["part"].x
    out["part"].y = data["part"].y
    if "s" in data["part"]:
        out["part"].s = data["part"].s
    if "keep" in data["part"]:
        # Carry a DropNode mask through, so the face-side augmentations can run
        # after subgraph_sampling without silently dropping its loss restriction.
        out["part"].keep = data["part"].keep
    for rel in (("face", "adj", "face"), ("face", "belongs_to", "part"),
                ("part", "contains", "face"), ("part", "contact", "part")):
        store = data[rel]
        out[rel].edge_index = store.edge_index
        if "edge_attr" in store:
            out[rel].edge_attr = store.edge_attr
    return out


def feature_masking(data: HeteroData, p: float) -> HeteroData:
    """
    Zero out each part-node feature independently with probability p.

    Part nodes carry 12 global properties (volume, area, CoG, inertia, bbox,
    fixed-flag). Masking forces the model to classify from graph topology and
    face aggregation even when individual properties are partially unknown.
    Face geometry is left intact.
    """
    if p <= 0.0:
        return data
    aug = _tensor_view(data)
    mask = torch.rand_like(data["part"].x) < p
    aug["part"].x = data["part"].x.masked_fill(mask, 0.0)   # only this tensor is new
    return aug


def face_masking(data: HeteroData, p: float) -> HeteroData:
    """
    Zero out each FACE feature entry independently with probability p.

    The face-side twin of feature_masking(). Face nodes carry 103 features
    [area_norm, closed_u, closed_v, shape_index 10x10]; masking individual entries
    forces the part representation to rest on the aggregate over many faces rather
    than on single surface descriptors.

    As on the part side the features are standardised before masking, so a zero is
    the TRAINING MEAN, not "missing" — the masking is a mean imputation. Entries of
    the 10x10 shape-index grid are masked independently, which does not preserve
    the grid's normalisation; that is the same trade-off feature_masking() already
    makes on the part features.
    """
    if p <= 0.0:
        return data
    aug = _tensor_view(data)
    mask = torch.rand_like(data["face"].x) < p
    aug["face"].x = data["face"].x.masked_fill(mask, 0.0)   # only this tensor is new
    return aug


def face_sampling(data: HeteroData, keep_ratio: float) -> HeteroData:
    """
    Drop a random subset of each part's FACES (DropNode on the face level), keeping
    at least one face per part.

    The face-side twin of subgraph_sampling(), and implemented the same way: the
    face feature matrix is NOT re-sliced (that churn is what made the old
    part-level implementation ~30x slower). Instead every edge incident to a
    dropped face is removed from all three face-bearing relations:

        ('face','adj','face')        both endpoints must be kept
        ('face','belongs_to','part') the source face must be kept
        ('part','contains','face')   the destination face must be kept

    A dropped face node then neither sends nor receives anything, and nothing reads
    it — only part nodes feed the classifier. That is EQUIVALENT to physically
    removing the face (verified in scripts/test_face_augmentation.py).

    At least one face per part is kept on purpose: a part with no incoming
    'belongs_to' edges would receive nothing from the face side at all, which is a
    different ablation (that is what ABLATE_FACES does) rather than an
    augmentation.
    """
    if keep_ratio >= 1.0:
        return data

    f2p = data[("face", "belongs_to", "part")].edge_index
    if f2p.numel() == 0:
        return data

    n_faces = int(data["face"].x.size(0))
    n_parts = int(data["part"].x.size(0))
    device  = data["face"].x.device

    # Each face belongs to exactly one part (the B-Rep builder guarantees this).
    part_of_face = torch.zeros(n_faces, dtype=torch.long, device=device)
    part_of_face[f2p[0]] = f2p[1]

    r    = torch.rand(n_faces, device=device)
    keep = r < keep_ratio
    # Force the highest-scoring face of every part, so no part loses all faces.
    best = torch.zeros(n_parts, device=device).scatter_reduce(
        0, part_of_face, r, reduce="amax", include_self=False)
    keep |= r >= best[part_of_face]

    aug = _tensor_view(data)

    fa = data[("face", "adj", "face")]
    alive = keep[fa.edge_index[0]] & keep[fa.edge_index[1]]
    aug[("face", "adj", "face")].edge_index = fa.edge_index[:, alive]
    if "edge_attr" in fa:
        aug[("face", "adj", "face")].edge_attr = fa.edge_attr[alive]

    aug[("face", "belongs_to", "part")].edge_index = f2p[:, keep[f2p[0]]]
    p2f = data[("part", "contains", "face")].edge_index
    aug[("part", "contains", "face")].edge_index = p2f[:, keep[p2f[1]]]

    return aug


def subgraph_sampling(data: HeteroData, keep_ratio: float) -> HeteroData:
    """
    Drop a random subset of the assembly's parts (DropNode), keeping at least one.

    Only two things change: the contact edges of dropped parts are removed, and the
    kept parts are marked in ``data['part'].keep`` so the training step restricts
    the loss to them. Faces, face-adjacency and the face<->part edges are left
    exactly as they are.

    That is EQUIVALENT to physically removing the dropped parts, because face edges
    never cross part boundaries: every face is connected only to faces of the same
    part and to its own part node. A dropped part can therefore reach a kept part
    only through a contact edge — and those are removed. The kept parts' logits are
    bit-identical either way (verified in scripts/test_subgraph_equivalence.py).

    The earlier version rebuilt the whole graph per training step, re-slicing the
    face feature matrix (>100k x 103 floats for the largest assembly). That churn
    fragmented the MPS allocator and made an augmented run take >13 h instead of
    ~20 min.
    """
    if keep_ratio >= 1.0:
        return data

    n_parts = data["part"].x.shape[0]
    device  = data["face"].x.device
    n_keep  = max(1, int(n_parts * keep_ratio))
    perm    = torch.randperm(n_parts, device=device)
    keep    = torch.zeros(n_parts, dtype=torch.bool, device=device)
    keep[perm[:n_keep]] = True

    aug   = _tensor_view(data)
    pc    = data[("part", "contact", "part")]
    ei    = pc.edge_index
    alive = keep[ei[0]] & keep[ei[1]]
    aug[("part", "contact", "part")].edge_index = ei[:, alive]
    if "edge_attr" in pc:
        aug[("part", "contact", "part")].edge_attr = pc.edge_attr[alive]
    aug["part"].keep = keep
    return aug


def dropedge_mask(data: HeteroData, p: float):
    """Column mask for DropEdge on ('face','adj','face'): keep each undirected
    pair with probability 1-p.

    Both stored directions of a pair share one decision, so the graph stays
    symmetric; self-loops (added by the B-Rep builder) are always kept. Returns
    None when nothing should be dropped. The caller swaps the store's tensors in
    place and restores them afterwards — cloning a HeteroData per step would copy
    the (large) face feature matrix, and copy.copy would share and thus corrupt it.
    """
    if p <= 0.0:
        return None
    ei = data[("face", "adj", "face")].edge_index
    if ei.shape[1] == 0:
        return None
    src, dst = ei[0].long(), ei[1].long()
    n = int(data["face"].x.size(0))
    key = torch.minimum(src, dst) * n + torch.maximum(src, dst)
    uniq, inv = torch.unique(key, return_inverse=True)
    keep_pair = torch.rand(uniq.numel(), device=ei.device) >= p
    return keep_pair[inv] | (src == dst)


def augment(data: HeteroData) -> HeteroData:
    """Part-feature masking, face masking, face DropNode, then part DropNode.

    Each step is a no-op at its neutral setting, so enabling a subset is safe.
    Part DropNode stays last because it is the only step that writes
    data['part'].keep; _tensor_view carries that mask on regardless, so the order
    is a convention rather than a requirement.
    """
    data = feature_masking(data,   p=AUG_FEAT_MASK_P)
    data = face_masking(data,      p=AUG_FACE_MASK_P)
    data = face_sampling(data,     keep_ratio=AUG_FACE_KEEP)
    data = subgraph_sampling(data, keep_ratio=AUG_SUBGRAPH_KEEP)
    return data


# ── Model factory ─────────────────────────────────────────────────────────────
def build_model():
    """FlatHeteroGNN (default, unchanged) or the decoupled AssemblyGNN."""
    if SPLIT_MODEL:
        m = AssemblyGNN(
            face_in_dim  = hp_flat["face_in_dim"],
            part_in_dim  = part_in_dim(PART_POSITION) + (N_TOPO if TOPO_FEATURES else 0),
            face_edge_dim= hp_flat["face_edge_dim"],
            part_edge_dim= (None if CONTACT_NO_ATTR else hp_flat["part_edge_dim"]),
            hidden_dim   = HIDDEN_DIM,
            heads        = HEADS,
            n_layers     = N_LAYERS,
            dropout      = DROPOUT,
            num_classes  = NUM_CLASSES,
            use_contact  = not NO_CONTACT,
            contact_mode = CONTACT_MODE,
            contact_dim  = (CONTACT_DIM or None),
            n_scalars    = N_SCALARS,
            readout_min  = READOUT_MIN,
            head         = HEAD,
            part_skip    = PART_SKIP,
        ).to(device)
        if PRETRAINED_ENCODER:
            state = torch.load(PRETRAINED_ENCODER, map_location=device, weights_only=False)
            m.encoder.load_state_dict(state)
            print(f"[train] loaded pretrained encoder ← {PRETRAINED_ENCODER}")
        if FREEZE_ENCODER or FREEZE_WARMUP > 0:
            for p in m.encoder.parameters():
                p.requires_grad = False
            why = "permanently" if FREEZE_ENCODER else f"for {FREEZE_WARMUP} warm-up epochs"
            print(f"[train] encoder frozen {why} (training head first)")
        return m

    return FlatHeteroGNN(
        face_in_dim  = hp_flat["face_in_dim"],
        part_in_dim  = part_in_dim(PART_POSITION) + (N_TOPO if TOPO_FEATURES else 0),
        face_edge_dim= hp_flat["face_edge_dim"],
        part_edge_dim= hp_flat["part_edge_dim"],
        hidden_dim   = HIDDEN_DIM,
        heads        = HEADS,
        n_layers     = N_LAYERS,
        dropout      = DROPOUT,
        num_classes  = NUM_CLASSES,
        face_readout = FACE_READOUT,
        readout_mode = READOUT_MODE,
        readout_bypass_attn = READOUT_BYPASS,
        raw_skip     = RAW_SKIP,
        readout_min  = READOUT_MIN,
    ).to(device)


# ── Loss factory ──────────────────────────────────────────────────────────────
def compute_class_weights(dataset: list) -> torch.Tensor:
    """Class weights from a dataset's part labels.

    WEIGHT_SCHEME='inv'  → full inverse-frequency (sklearn 'balanced'); aggressive
                           (max/min ratio ~12x here → can over-correct, hurting the
                           majority class).
    WEIGHT_SCHEME='sqrt' → sqrt inverse-frequency, renormalised to mean≈1; milder
                           (ratio ~3.5x), usually a better accuracy/balance trade-off.
    """
    counts = torch.zeros(NUM_CLASSES)
    for data in dataset:
        y = data["part"].y
        for c in range(NUM_CLASSES):
            counts[c] += (y == c).sum().item()
    total = counts.sum()
    w = total / (NUM_CLASSES * counts.clamp(min=1))
    if WEIGHT_SCHEME == "sqrt":
        w = w.sqrt()
        w = w / w.mean()
    return w.to(device)


def make_criterion(train_set: list):
    """
    Build the loss callable used for both training and evaluation.

    Default: plain (unweighted) cross-entropy — focal loss stays OFF unless
    `flat_hetero.use_focal` is set to true in hyperparameters.json.
    """
    weight = compute_class_weights(train_set) if USE_CLASS_WEIGHTS else None
    if USE_FOCAL:
        print(f"[train] loss: FocalLoss(gamma={FOCAL_GAMMA}, "
              f"class_weights={USE_CLASS_WEIGHTS})")
        return FocalLoss(gamma=FOCAL_GAMMA, weight=weight).to(device)
    print(f"[train] loss: cross-entropy (class_weights={USE_CLASS_WEIGHTS}, "
          f"label_smoothing={LABEL_SMOOTHING})")
    return lambda logits, targets: F.cross_entropy(
        logits, targets, weight=weight, label_smoothing=LABEL_SMOOTHING)


# ── Evaluation helper ─────────────────────────────────────────────────────────
_NAN_METRICS = {k: float("nan") for k in
                ("loss", "nll", "loss_part", "nll_part", "bal_acc", "macro_f1")}


def evaluate(m: FlatHeteroGNN, dataset: list, criterion=None) -> dict:
    m.eval()
    if criterion is None:
        criterion = lambda logits, targets: F.cross_entropy(logits, targets)
    all_pred, all_true, all_out, all_y = [], [], [], []
    total_loss = total_nll = 0.0
    with torch.no_grad():
        for data in dataset:
            out  = m(data)
            y    = data["part"].y
            total_loss += criterion(out, y).item()
            # Plain, unweighted cross-entropy as well: the criterion differs between
            # loss variants (focal, class weights, label smoothing), so only this
            # one is comparable across runs (and it is the NLL of the probabilities).
            total_nll  += F.cross_entropy(out, y).item()
            all_out.append(out); all_y.append(y)
            all_pred.append(out.argmax(dim=1).cpu().numpy())
            all_true.append(y.cpu().numpy())
    if not all_pred:
        return dict(_NAN_METRICS)
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    # 'loss'/'nll' average per ASSEMBLY (each assembly counts once, whatever its
    # size: a 10-part assembly weighs as much as a 581-part one). The *_part
    # variants average over all PARTS of the data set: the criterion / the plain
    # cross-entropy applied once to the concatenated logits.
    out_all, y_all = torch.cat(all_out), torch.cat(all_y)
    return {
        "loss":      total_loss / len(dataset),
        "nll":       total_nll / len(dataset),
        "loss_part": criterion(out_all, y_all).item(),
        "nll_part":  F.cross_entropy(out_all, y_all).item(),
        "bal_acc":  balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        # Confusion counts (rows = true, cols = predicted, all NUM_CLASSES classes),
        # so the held-out folds can be pooled per epoch afterwards: summing the
        # matrices of all folds gives the pooled balanced accuracy / macro F1 of
        # that epoch. Pure bookkeeping, touches no RNG state.
        "cm": confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))),
    }


# ── Training loop ─────────────────────────────────────────────────────────────
def train_model(train_names: list, val_names: list) -> tuple:
    """
    Train a fresh FlatHeteroGNN on `train_names`; evaluate on `val_names` each epoch.
    Scaler is fitted on training data only to avoid leakage.
    Returns: (model, history, scaler)  — the train-fitted scaler is returned so
    held-out assemblies can be transformed with the SAME scaler (no leakage).
    """
    train_features = np.vstack([_part_feats(n) for n in train_names])
    scaler = StandardScaler().fit(train_features)

    # Fix A: fit a SEPARATE scaler on TRAIN face features only (no leakage),
    # mirroring the part scaler. Skipped when ablating or normalisation is off.
    face_scaler = BrepScalers()
    if NORMALIZE_FACES and not ABLATE_FACES:
        face_feats = [g.x.numpy() for n in train_names
                      for i, g in raw_data[n]["brep"].items() if g.num_nodes > 0]
        if face_feats:
            face_scaler.face = StandardScaler().fit(np.vstack(face_feats))
    # Edge scaler, likewise on TRAIN edges only (after the log1p of edge_features).
    edge_feats = [edge_features(g.edge_attr.numpy()) for n in train_names
                  for i, g in raw_data[n]["brep"].items() if g.edge_attr.shape[0] > 0]
    if edge_feats:
        face_scaler.edge = StandardScaler().fit(np.vstack(edge_feats))

    train_set = [build_hetero_data(n, scaler, device, face_scaler) for n in train_names]
    val_set   = [build_hetero_data(n, scaler, device, face_scaler) for n in val_names]

    m     = build_model()
    criterion = make_criterion(train_set)
    optim = torch.optim.Adam([p for p in m.parameters() if p.requires_grad],
                             lr=LR, weight_decay=WEIGHT_DECAY)
    sched = (None if NO_SCHEDULER
             else torch.optim.lr_scheduler.StepLR(optim, step_size=STEP_SIZE, gamma=LR_GAMMA))

    # Part-level minibatches (PART_BATCH): per-part graphs of every training part,
    # with sampling weights per PART_WEIGHT. The evaluation keeps the assembly
    # graphs — with no contact edges the logits are identical either way.
    train_parts, part_probs = [], None
    if PART_BATCH:
        for n, g in zip(train_names, train_set):
            train_parts += split_parts(g)
        labels = np.concatenate([raw_data[n]["labels"].numpy() for n in train_names])
        raw_x  = np.vstack([raw_data[n]["param"].x.numpy() for n in train_names])
        part_probs = sampling_weights(labels, raw_x, PART_WEIGHT)
        print(f"[train] part batches: {len(train_parts)} parts, batch {PART_BATCH}, "
              f"weighting {PART_WEIGHT}, {int(np.ceil(len(train_parts) / PART_BATCH))} steps/epoch")

    def epoch_steps():
        """The training graphs of one epoch: whole assemblies (default) or
        batches of single parts (PART_BATCH)."""
        if not PART_BATCH:
            for idx in torch.randperm(len(train_set)).tolist():
                yield augment(train_set[idx]) if AUG_ENABLED else train_set[idx]
            return
        n = len(train_parts)
        order = (torch.randperm(n) if part_probs is None
                 else torch.multinomial(part_probs, n, replacement=True))
        for b in range(0, n, PART_BATCH):
            yield Batch.from_data_list([train_parts[j] for j in order[b:b + PART_BATCH].tolist()])

    history = []
    best_val, best_state = -1.0, None   # best-val checkpoint (nested CV only)
    for epoch in range(1, EPOCHS + 1):
        # Gradual unfreezing: after FREEZE_WARMUP epochs, unfreeze the pretrained
        # encoder and rebuild the optimizer with a smaller LR for the encoder
        # (discriminative fine-tuning) — but only when NOT permanently frozen.
        if (FREEZE_WARMUP > 0 and not FREEZE_ENCODER
                and hasattr(m, "encoder") and epoch == FREEZE_WARMUP + 1):
            for p in m.encoder.parameters():
                p.requires_grad = True
            enc_ids = {id(p) for p in m.encoder.parameters()}
            optim = torch.optim.Adam([
                {"params": list(m.encoder.parameters()), "lr": LR * ENCODER_LR_MULT},
                {"params": [p for p in m.parameters() if id(p) not in enc_ids],
                 "lr": LR},
            ], weight_decay=WEIGHT_DECAY)
            sched = (None if NO_SCHEDULER
                     else torch.optim.lr_scheduler.StepLR(optim, step_size=STEP_SIZE, gamma=LR_GAMMA))
            print(f"[train] unfroze encoder at epoch {epoch} "
                  f"(encoder lr={LR*ENCODER_LR_MULT:.2e}, head lr={LR:.2e})")
        m.train()
        train_loss, n_steps = 0.0, 0
        for data in epoch_steps():
            # DropEdge: swap in the thinned face-adjacency for this step only,
            # then restore (evaluation always sees the full graph).
            store = data[("face", "adj", "face")]
            keep  = dropedge_mask(data, DROPEDGE)
            if keep is not None:
                ei_full, ea_full = store.edge_index, store.edge_attr
                store.edge_index = ei_full[:, keep]
                store.edge_attr  = ea_full[keep]
            optim.zero_grad()
            out = m(data)
            y   = data["part"].y
            if "keep" in data["part"]:          # DropNode: loss over kept parts only
                k = data["part"].keep
                out, y = out[k], y[k]
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            optim.step()
            train_loss += loss.item()
            n_steps += 1
            if keep is not None:
                store.edge_index, store.edge_attr = ei_full, ea_full
        if sched is not None:
            sched.step()
        # The augmentations allocate differently shaped tensors in every step
        # (a new part/face subset each time), which fragments the MPS caching
        # allocator: without this, an augmented run slows down superlinearly
        # (30 epochs took >600 s instead of the ~350 s implied by 10 epochs).
        if (AUG_ENABLED or DROPEDGE > 0.0) and device == "mps":
            torch.mps.empty_cache()
        train_loss /= max(n_steps, 1)

        tr  = evaluate(m, train_set, criterion)
        val = evaluate(m, val_set, criterion) if val_set else dict(_NAN_METRICS)
        history.append(dict(
            epoch=epoch,
            train_loss=train_loss,
            train_bal_acc=tr["bal_acc"],
            train_macro_f1=tr["macro_f1"],
            val_loss=val["loss"],
            train_nll=tr["nll"],
            val_nll=val["nll"],
            train_loss_part=tr["loss_part"],
            val_loss_part=val["loss_part"],
            train_nll_part=tr["nll_part"],
            val_nll_part=val["nll_part"],
            val_bal_acc=val["bal_acc"],
            val_macro_f1=val["macro_f1"],
            lr=optim.param_groups[0]["lr"],
            # held-out confusion counts, row-major, space separated (see evaluate)
            val_cm=(" ".join(map(str, val["cm"].ravel().tolist())) if "cm" in val else ""),
        ))

        # Keep the best-val model ONLY under nested CV (val_set = inner val, never
        # the test fold) → selecting on it is leakage-free.
        if NESTED_CV and val_set and not np.isnan(val["bal_acc"]) and val["bal_acc"] > best_val:
            best_val   = val["bal_acc"]
            best_state = copy.deepcopy(m.state_dict())

        if epoch % 10 == 0 or epoch == 1:
            val_str = (f"  val_loss {val['loss']:.4f}  val_nll_part {val['nll_part']:.4f}"
                       f"  val_bal_acc {val['bal_acc']:.3f}"
                       if val_set else "")
            print(f"  epoch {epoch:>3}  loss {train_loss:.4f}  "
                  f"bal_acc {tr['bal_acc']:.3f}{val_str}")

    if best_state is not None:
        m.load_state_dict(best_state)
        print(f"[train] restored best-val checkpoint (inner-val bal_acc={best_val:.3f})")

    return m, history, scaler, face_scaler


# ─────────────────────────────────────────────────────────────────────────────
# Prediction / reporting helpers
# ─────────────────────────────────────────────────────────────────────────────
def predict(m: FlatHeteroGNN, dataset: list):
    """Return (y_true, y_pred) as concatenated 1-D numpy arrays over a dataset."""
    m.eval()
    yt, yp = [], []
    with torch.no_grad():
        for data in dataset:
            out = m(data)
            yp.append(out.argmax(dim=1).cpu().numpy())
            yt.append(data["part"].y.cpu().numpy())
    if not yt:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.concatenate(yt), np.concatenate(yp)


def predict_proba(m: FlatHeteroGNN, dataset: list):
    """Return (y_true, softmax probabilities) over a dataset, rows in the same
    order as predict()."""
    m.eval()
    yt, pr = [], []
    with torch.no_grad():
        for data in dataset:
            pr.append(F.softmax(m(data), dim=1).cpu().numpy())
            yt.append(data["part"].y.cpu().numpy())
    if not yt:
        return np.array([], dtype=int), np.zeros((0, NUM_CLASSES))
    return np.concatenate(yt), np.concatenate(pr)


def classwise_accuracy_df(y_true, y_pred) -> pd.DataFrame:
    """Per-class accuracy (= recall): correct / support for each class."""
    rows = []
    for c in range(NUM_CLASSES):
        mask = y_true == c
        support = int(mask.sum())
        acc = float((y_pred[mask] == c).mean()) if support > 0 else float("nan")
        rows.append({"class": le.classes_[c], "support": support, "accuracy": acc})
    return pd.DataFrame(rows)


def save_confusion_matrix(y_true, y_pred, path, title, normalize=True):
    """Save a row-normalised (per true class) confusion-matrix heatmap."""
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    if normalize:
        row = cm.sum(axis=1, keepdims=True)
        disp = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    else:
        disp = cm

    fig, ax = plt.subplots(figsize=(0.8 * NUM_CLASSES + 3, 0.8 * NUM_CLASSES + 2))
    im = ax.imshow(disp, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(labels); ax.set_yticks(labels)
    ax.set_xticklabels(le.classes_, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(le.classes_, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title, fontsize=12)
    thr = (disp.max() if disp.size else 1.0) / 2.0
    for i in labels:
        for j in labels:
            v = disp[i, j]
            txt = (f"{v:.2f}" if normalize else f"{int(v)}") if v > 0 else "·"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if v > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_placeholder_artifacts():
    """Write the rule's declared outputs when no deployment model was trained.

    The Snakemake rule declares checkpoint / history / label-encoder as outputs,
    so they must exist even with FINAL_MODEL=0. Nothing in the repository reads
    the checkpoint, so instead of a stub that looks like a model, the file states
    plainly that none was trained. The label encoder is written for real — it
    needs no training.
    """
    torch.save({
        "final_model_trained": False,
        "note": "FINAL_MODEL=0 — no deployment model was trained for this run. "
                "All reported metrics come from the cross-validation folds. "
                "Re-run with FINAL_MODEL=1 to obtain a deployable checkpoint.",
        "num_classes":        NUM_CLASSES,
        "flat_hetero_params": hp_flat,
    }, OUT_CHECKPOINT)

    pd.DataFrame(columns=["epoch", "train_loss", "train_bal_acc", "train_macro_f1",
                          "val_loss", "val_bal_acc", "val_macro_f1", "lr"]
                 ).to_csv(OUT_HISTORY, index=False)

    with open(OUT_ENCODER, "wb") as f:
        pickle.dump({"label_names": list(le.classes_), "num_classes": NUM_CLASSES}, f)

    print(f"[train] deployment model SKIPPED (FINAL_MODEL=1 to train it)")
    print(f"[train] placeholder    → {OUT_CHECKPOINT}")


def save_model_artifacts(model, history, val_names):
    """Save checkpoint, history CSV, label encoder and the training curve."""
    torch.save({
        "model_state_dict":   model.state_dict(),
        "epoch":              EPOCHS,
        "num_classes":        NUM_CLASSES,
        "flat_hetero_params": hp_flat,
    }, OUT_CHECKPOINT)

    pd.DataFrame(history).to_csv(OUT_HISTORY, index=False)

    with open(OUT_ENCODER, "wb") as f:
        pickle.dump({"label_names": list(le.classes_), "num_classes": NUM_CLASSES}, f)

    out_plot = str(MODEL_DIR / "training_curve.png")
    hist_df  = pd.DataFrame(history)
    has_val  = bool(val_names) and not hist_df["val_loss"].isna().all()

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle("FlatHeteroGNN — Training" + (" & Validation" if has_val else ""), fontsize=13)
    ax.plot(hist_df["epoch"], hist_df["train_loss"],    label="Train loss",    color="steelblue")
    ax.plot(hist_df["epoch"], hist_df["train_bal_acc"], label="Train bal_acc", color="steelblue",
            linestyle="--")
    if has_val:
        ax.plot(hist_df["epoch"], hist_df["val_loss"],    label="Val loss",    color="tomato")
        ax.plot(hist_df["epoch"], hist_df["val_bal_acc"], label="Val bal_acc", color="tomato",
                linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Value"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_plot, dpi=120)
    plt.close(fig)
    print(f"[train] checkpoint     → {OUT_CHECKPOINT}")
    print(f"[train] history        → {OUT_HISTORY}")
    print(f"[train] loss plot      → {out_plot}")


def save_cv_curves(histories, out_png, out_csv):
    """Plot & save the train/held-out loss and balanced accuracy over epochs for all
    CV folds (thin = per fold, thick = mean across folds). Also dumps the raw
    per-fold, per-epoch history as CSV so any curve can be re-plotted later.

    Note: 'held-out' is the inner-val fold under nested CV, else the test fold used
    only for monitoring (no model selection when not nested → no leakage).
    """
    rows = []
    for fi, h in enumerate(histories):
        for r in h:
            rows.append({"fold": fi, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # The per-part cross-entropy (train/val_nll_part) stays in the CSV but is not plotted.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for h in histories:
        hd = pd.DataFrame(h)
        axes[0].plot(hd["epoch"], hd["train_loss"], color="steelblue", alpha=0.25, lw=1)
        axes[0].plot(hd["epoch"], hd["val_loss"],   color="tomato",    alpha=0.25, lw=1)
        axes[1].plot(hd["epoch"], hd["train_bal_acc"], color="steelblue", alpha=0.25, lw=1)
        axes[1].plot(hd["epoch"], hd["val_bal_acc"],   color="tomato",    alpha=0.25, lw=1)
    mean = df.groupby("epoch").mean(numeric_only=True).reset_index()
    axes[0].plot(mean["epoch"], mean["train_loss"], color="steelblue", lw=2.5, label="Train (mean)")
    axes[0].plot(mean["epoch"], mean["val_loss"],   color="tomato",    lw=2.5, label="Held-out (mean)")
    axes[0].set_title("Loss");              axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(mean["epoch"], mean["train_bal_acc"], color="steelblue", lw=2.5, label="Train (mean)")
    axes[1].plot(mean["epoch"], mean["val_bal_acc"],   color="tomato",    lw=2.5, label="Held-out (mean)")
    axes[1].set_title("Balanced accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle("CV training curves  (thin = per fold, thick = mean across folds)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def print_classwise(cw: pd.DataFrame):
    print(f"\n  {'class':<16} {'support':>8} {'accuracy':>10}")
    print("  " + "-" * 36)
    for _, r in cw.iterrows():
        acc = "   n/a" if pd.isna(r["accuracy"]) else f"{r['accuracy']:.3f}"
        print(f"  {r['class']:<16} {int(r['support']):>8} {acc:>10}")


def make_assembly_splits(assemblies):
    """
    Assembly-level Train/Validation/Test split. Whole assemblies stay together
    (no leakage — the contact graph links parts of the same assembly).

    Target fractions apply to the NUMBER OF PARTS, not the number of assemblies
    (assemblies vary a lot in size). Assemblies are shuffled (reproducibly via
    split_seed) and greedily assigned to the test, then val bucket until their
    part-count target is met; the rest go to train. An assembly is only added to
    a bucket if it does not overshoot the remaining target by more than half its
    own size. Explicit val_assemblies/test_assemblies override everything.
    """
    aset = list(assemblies)
    if VAL_ASSEMBLIES or TEST_ASSEMBLIES:
        vset, tset = set(VAL_ASSEMBLIES), set(TEST_ASSEMBLIES)
        val   = [a for a in aset if a in vset]
        test  = [a for a in aset if a in tset]
        train = [a for a in aset if a not in vset and a not in tset]
        return train, val, test

    counts = {a: int(raw_data[a]["labels"].shape[0]) for a in aset}
    total  = sum(counts.values())
    test_target = TEST_FRAC * total
    val_target  = VAL_FRAC  * total

    def _greedy(seed):
        rng   = np.random.default_rng(seed)
        order = [aset[i] for i in rng.permutation(len(aset))]
        test, val, train = [], [], []
        t_sum = v_sum = 0
        for a in order:
            c = counts[a]
            if t_sum < test_target and (test_target - t_sum) >= c / 2:
                test.append(a);  t_sum += c
            elif v_sum < val_target and (val_target - v_sum) >= c / 2:
                val.append(a);   v_sum += c
            else:
                train.append(a)
        return train, val, test

    def _train_classes(train):
        s = set()
        for a in train:
            s.update(int(x) for x in raw_data[a]["labels"].tolist())
        return s

    # Start at split_seed; take the first seed whose TRAIN holds all classes
    # (a class absent from train is unlearnable). Deterministic & reproducible.
    train = val = test = None
    for off in range(0, 60):
        train, val, test = _greedy(SPLIT_SEED + off)
        if len(_train_classes(train)) >= NUM_CLASSES:
            if off > 0:
                print(f"[train] split_seed adjusted {SPLIT_SEED} → {SPLIT_SEED + off} "
                      f"for full train-class coverage")
            break
    return sorted(train), sorted(val), sorted(test)


def metrics_row(split_name, names, model, scaler, face_scaler=None):
    """Compute a metrics row + (y_true, y_pred) for a set of assemblies."""
    if not names:
        empty = np.array([], dtype=int)
        return None, (empty, empty)
    ds = [build_hetero_data(n, scaler, device, face_scaler) for n in names]
    yt, yp = predict(model, ds)
    row = {
        "split": split_name,
        "n_assemblies": len(names),
        "n_parts": int(len(yt)),
        "accuracy": float((yt == yp).mean()) if len(yt) else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(yt, yp) if len(yt) else float("nan"),
        "macro_f1": f1_score(yt, yp, labels=list(range(NUM_CLASSES)),
                             average="macro", zero_division=0),
    }
    return row, (yt, yp)


def per_assembly_rows(names, split_name, model, scaler, face_scaler=None):
    """
    One metrics row per assembly (metrics over that assembly's parts only).
    macro_f1 is averaged over the classes PRESENT in this assembly (true or
    predicted) — not the fixed 10-class set — so a perfectly classified
    assembly reaches macro_f1 = 1 instead of (#present)/10.
    """
    rows = []
    for a in names:
        yt, yp = predict(model, [build_hetero_data(a, scaler, device, face_scaler)])
        n = int(len(yt))
        present = sorted(set(yt.tolist()) | set(yp.tolist())) if n else []
        rows.append({
            "assembly": a,
            "split": split_name,
            "n_parts": n,
            "accuracy": float((yt == yp).mean()) if n else float("nan"),
            "balanced_accuracy": balanced_accuracy_score(yt, yp) if n else float("nan"),
            "macro_f1": f1_score(yt, yp, labels=present, average="macro",
                                 zero_division=0) if n else float("nan"),
        })
    return rows


def archive_experiment(tag: str):
    """Copy this run's metrics into output/experiments/<tag>/ so multiple
    experiment configurations (e.g. faces normalised vs. ablated) coexist and
    can be compared side by side. No-op if EXPERIMENT_TAG is empty."""
    if not tag:
        return
    import shutil
    dest = MODEL_DIR / "experiments" / tag
    dest.mkdir(parents=True, exist_ok=True)
    for src in (OUT_CVMETRICS, OUT_CLASSWISE, OUT_PERASM, OUT_CONFUSION, OUT_PREDS,
                OUT_CURVES, OUT_CVHIST):
        if Path(src).exists():
            shutil.copy(src, dest / Path(src).name)
    with open(dest / "run_config.json", "w") as f:
        json.dump({
            "experiment_tag":  tag,
            **({"brep_file": BREP_FILE} if BREP_FILE != "brep_graphs.pt" else {}),
            "normalize_faces": NORMALIZE_FACES,
            "ablate_faces":    ABLATE_FACES,
            "face_readout":    FACE_READOUT,
            "readout_mode":    READOUT_MODE,
            "readout_bypass":  READOUT_BYPASS,
            "raw_skip":        RAW_SKIP,
            "topo_features":   TOPO_FEATURES,
            "label_smoothing": LABEL_SMOOTHING,
            "readout_min": READOUT_MIN,
            "head":        HEAD,
            "part_skip":   PART_SKIP,
            "no_contact":      NO_CONTACT,
            "split_model":     SPLIT_MODEL,
            "pretrained_encoder": PRETRAINED_ENCODER,
            "freeze_encoder":  FREEZE_ENCODER,
            # Fine-tuning schedule — must be archived so a run's optimisation
            # schedule is provable from the artefacts alone (transfer de-confound).
            "freeze_warmup":   FREEZE_WARMUP,
            "encoder_lr_mult": ENCODER_LR_MULT,
            "contact_mode":    CONTACT_MODE,
            "contact_dim":     CONTACT_DIM,
            "part_scalars":    sorted(PART_SCALARS),
            "contact_rewire":  CONTACT_REWIRE,
            "contact_no_attr": CONTACT_NO_ATTR,
            "param_graph_file": PARAM_GRAPH_FILE,
            "feature_version": FEATURE_VERSION,
            "part_position":   PART_POSITION,
            "dropedge":        DROPEDGE,
            "part_batch":      PART_BATCH,
            "part_weight":     PART_WEIGHT if PART_BATCH else None,
            "augmentation":    {"enabled": AUG_ENABLED, "feat_mask_p": AUG_FEAT_MASK_P,
                                "subgraph_keep": AUG_SUBGRAPH_KEEP,
                                "face_mask_p": AUG_FACE_MASK_P,
                                "face_keep": AUG_FACE_KEEP},
            "learning_rate":   LR,
            "weight_decay":    WEIGHT_DECAY,
            "use_class_weights": USE_CLASS_WEIGHTS,
            "use_focal":       USE_FOCAL,
            "focal_gamma":     FOCAL_GAMMA,
            "weight_scheme":   WEIGHT_SCHEME,
            "hidden_dim":      HIDDEN_DIM,
            "heads":           HEADS,
            "n_layers":        N_LAYERS,
            "dropout":         DROPOUT,
            "loao_cv":         LOAO_CV,
            "cv_folds":        CV_FOLDS,
            "group_families":  GROUP_FAMILIES,
            "nested_cv":       NESTED_CV,
            "final_model":     FINAL_MODEL,
            "inner_val_frac":  INNER_VAL_FRAC,
            "epochs":          EPOCHS,
            "num_classes":     NUM_CLASSES,
            "split_seed":      SPLIT_SEED,
        }, f, indent=2)
    print(f"[train] experiment archived → {dest}")


def make_group_kfold(assemblies, k, seed):
    """Partition assemblies into k folds (whole assemblies → no leakage).

    Assemblies are shuffled (reproducibly via seed) and assigned greedily to the
    currently least-loaded fold by PART COUNT, so folds are size-balanced. The
    seed is advanced until every fold's COMPLEMENT (its training set) contains all
    classes — a class absent from a fold's training set would be unlearnable.
    """
    aset = list(assemblies)
    counts = {a: int(raw_data[a]["labels"].shape[0]) for a in aset}
    full = set(range(NUM_CLASSES))
    # Partition unit = design family (see design_families.py): variants of one
    # design never straddle folds. Singleton families == plain per-assembly grouping.
    units  = group_units(aset)
    ucount = {u: sum(counts[a] for a in m) for u, m in units.items()}
    ukeys  = list(units)

    def _partition(s):
        # LPT heuristic: largest units first → assign to least-loaded fold.
        # Balances part counts well; the seed shuffles ties (equal-size units)
        # and gives variation for the class-coverage search below.
        rng = np.random.default_rng(s)
        shuffled = [ukeys[i] for i in rng.permutation(len(ukeys))]
        order = sorted(shuffled, key=lambda u: -ucount[u])
        folds = [[] for _ in range(k)]
        load  = [0] * k
        for u in order:
            j = int(np.argmin(load))
            folds[j].extend(units[u]); load[j] += ucount[u]
        return folds

    def _train_covers_all(folds):
        for f in folds:
            fset = set(f)
            cov = set()
            for a in aset:
                if a not in fset:
                    cov.update(int(x) for x in raw_data[a]["labels"].tolist())
            if cov != full:
                return False
        return True

    for off in range(60):
        folds = _partition(seed + off)
        if _train_covers_all(folds):
            if off > 0:
                print(f"[train] cv seed adjusted {seed} → {seed + off} "
                      f"for full train-class coverage in every fold")
            return folds
    return _partition(seed)   # fallback (coverage not fully achievable)


def make_inner_val(train_names, val_frac, seed):
    """Split TRAIN assemblies into (inner_train, inner_val) by part count (no leakage),
    ensuring inner_train still covers all classes. Used for nested CV / early stopping."""
    aset   = list(train_names)
    counts = {a: int(raw_data[a]["labels"].shape[0]) for a in aset}
    total  = sum(counts.values())
    target = val_frac * total
    full   = set(range(NUM_CLASSES))

    units  = group_units(aset)
    ucount = {u: sum(counts[a] for a in m) for u, m in units.items()}
    ukeys  = list(units)

    def _pick(s):
        # RANDOM draw, stratified by family size. The families are ranked by part
        # count and cut into three size strata; the inner val is then filled by
        # drawing round-robin from the (shuffled) strata until the part-count
        # target is met. A design family is never split between inner-train and
        # inner-val.
        #
        # The earlier version took the SMALLEST families first. That made the inner
        # val a collection of tiny assemblies (a noisy selection signal) and stripped
        # the inner-train set of exactly the diversity those families contribute,
        # which is why the only nested run so far (0.382) was not interpretable.
        rng   = np.random.default_rng(s)
        order = sorted(ukeys, key=lambda u: -ucount[u])
        n     = len(order)
        strata = [order[:n // 3], order[n // 3: 2 * n // 3], order[2 * n // 3:]]
        for st in strata:
            rng.shuffle(st)
        queues = [list(st) for st in strata if st]
        rng.shuffle(queues)

        # At least MIN_UNITS families (a one-assembly inner val is a noisy
        # selection signal), and never more than CAP x the part-count target.
        MIN_UNITS, CAP = 3, 1.25
        val, vsum, taken, i = [], 0, 0, 0
        while queues and (vsum < target or taken < MIN_UNITS):
            q = queues[i % len(queues)]
            u = q.pop(0)
            if not q:
                queues.remove(q)
            else:
                i += 1
            if vsum + ucount[u] <= target * CAP:
                val.extend(units[u]); vsum += ucount[u]; taken += 1
        vset = set(val)
        return [a for a in aset if a not in vset], val

    for off in range(60):
        tr, va = _pick(seed + off)
        if not va:
            continue
        cov = set()
        for a in tr:
            cov.update(int(x) for x in raw_data[a]["labels"].tolist())
        if cov == full:
            return tr, va
    return _pick(seed)


def run_cv(folds, mode_label):
    """Run grouped cross-validation over `folds` (each fold = list of assemblies).

    LOAO is the special case folds = [[a] for a in ASSEMBLIES]. For every fold the
    model is trained on the complement and evaluated on the held-out fold. Reports:
    per-fold metrics + MEAN/STD, the POOLED held-out metrics (the headline number —
    robust when single folds lack classes), pooled classwise accuracy + confusion,
    per-assembly held-out metrics, and finally a deployment model trained on ALL
    assemblies.
    """
    print(f"\n{'='*70}")
    print(f"[train] {mode_label} — {len(folds)} folds over {len(ASSEMBLIES)} assemblies")
    print(f"{'='*70}")

    all_names = list(ASSEMBLIES)
    fold_rows, all_true, all_pred, pa_rows, fold_histories = [], [], [], [], []
    all_ids = []   # (assembly, part_idx) per prediction row — see below
    all_prob = []  # softmax probabilities per prediction row (calibration, ensembles)
    for fi, fold in enumerate(folds):
        test_names = list(fold)
        train_pool = [a for a in all_names if a not in set(test_names)]
        if NESTED_CV:
            # Inner val split from the training pool (never the test fold) → the model
            # is selected on the inner val, keeping the outer test set untouched.
            inner_train, inner_val = make_inner_val(train_pool, INNER_VAL_FRAC, SPLIT_SEED + fi)
            print(f"\n--- Fold {fi}: test={test_names}  "
                  f"(train {len(inner_train)} + inner-val {len(inner_val)}) ---")
            m, hist, scaler, face_scaler = train_model(inner_train, inner_val)
        else:
            print(f"\n--- Fold {fi}: test={test_names}  (train on {len(train_pool)} assemblies) ---")
            m, hist, scaler, face_scaler = train_model(train_pool, test_names)
        fold_histories.append(hist)
        if USE_WANDB:
            import wandb
            for r in hist:
                wandb.log({f"fold{fi}/train_loss": r["train_loss"],
                           f"fold{fi}/val_loss":    r["val_loss"],
                           f"fold{fi}/train_bal_acc": r["train_bal_acc"],
                           f"fold{fi}/val_bal_acc":   r["val_bal_acc"],
                           "epoch": r["epoch"]})

        test_set = [build_hetero_data(n, scaler, device, face_scaler) for n in test_names]
        yt, pr = predict_proba(m, test_set)
        yp = pr.argmax(1) if len(yt) else np.array([], dtype=int)
        all_true.append(yt); all_pred.append(yp); all_prob.append(pr)
        # predict() concatenates in test_set order, and within an assembly in node
        # order, so (assembly, node index) identifies each row. The node index IS
        # the MERGED part index of data/RoCAD/<a>/processed/part_map.json
        # ("old_to_new" maps a raw solid index onto it) — verified n_merged ==
        # n_parts for all 20 assemblies. This is the join key against UV-Net,
        # whose stems <assembly>__part<N> carry the RAW index N.
        all_ids.append([(n, i) for n in test_names
                        for i in range(int(raw_data[n]["labels"].shape[0]))])

        bal = balanced_accuracy_score(yt, yp) if len(yt) else float("nan")
        f1  = f1_score(yt, yp, labels=list(range(NUM_CLASSES)),
                       average="macro", zero_division=0)
        acc = float((yt == yp).mean()) if len(yt) else float("nan")
        fold_id = test_names[0] if len(test_names) == 1 else f"fold_{fi}"
        fold_rows.append({"fold": fold_id, "n_assemblies": len(test_names),
                          "n_parts": int(len(yt)), "accuracy": acc,
                          "balanced_accuracy": bal, "macro_f1": f1})
        print(f"  [fold {fold_id}]  acc {acc:.3f}  bal_acc {bal:.3f}  macro_f1 {f1:.3f}")
        pa_rows += per_assembly_rows(test_names, "cv_heldout", m, scaler, face_scaler)

    # ── Pooled held-out predictions (the headline metric) ──────────────────────
    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=int)
    y_pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=int)

    # Persist raw pooled predictions (with fold + label names) for later re-analysis
    if len(y_true):
        fold_col = np.concatenate([np.full(len(all_true[i]), fold_rows[i]["fold"], dtype=object)
                                   for i in range(len(all_true))])
        ids = [t for fold_ids in all_ids for t in fold_ids]
        assert len(ids) == len(y_true), (
            f"id/prediction length mismatch: {len(ids)} vs {len(y_true)}")
        pd.DataFrame({"fold": fold_col,
                      "assembly": [a for a, _ in ids],
                      "part_idx": [i for _, i in ids],
                      "y_true": y_true, "y_pred": y_pred,
                      "true_label": [le.classes_[c] for c in y_true],
                      "pred_label": [le.classes_[c] for c in y_pred],
                      **{f"p_{c}": col for c, col in
                         zip(le.classes_, np.concatenate(all_prob).T)}}).to_csv(OUT_PREDS, index=False)

    pooled_acc = float((y_true == y_pred).mean()) if len(y_true) else float("nan")
    pooled_bal = balanced_accuracy_score(y_true, y_pred) if len(y_true) else float("nan")
    pooled_f1  = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                          average="macro", zero_division=0)

    # ── Aggregate fold metrics (mean ± std) + POOLED row ───────────────────────
    cv_df = pd.DataFrame(fold_rows)
    mean_row = {"fold": "MEAN", "n_assemblies": int(cv_df["n_assemblies"].sum()),
                "n_parts": int(cv_df["n_parts"].sum())}
    std_row  = {"fold": "STD",  "n_assemblies": 0, "n_parts": 0}
    pool_row = {"fold": "POOLED", "n_assemblies": int(cv_df["n_assemblies"].sum()),
                "n_parts": int(len(y_true)), "accuracy": pooled_acc,
                "balanced_accuracy": pooled_bal, "macro_f1": pooled_f1}
    for col in ("accuracy", "balanced_accuracy", "macro_f1"):
        mean_row[col] = float(cv_df[col].mean())
        std_row[col]  = float(cv_df[col].std(ddof=0))
    cv_df = pd.concat([cv_df, pd.DataFrame([mean_row, std_row, pool_row])],
                      ignore_index=True)
    cv_df.to_csv(OUT_CVMETRICS, index=False)

    pd.DataFrame(pa_rows).to_csv(OUT_PERASM, index=False)
    save_cv_curves(fold_histories, OUT_CURVES, OUT_CVHIST)

    print(f"\n{'='*70}\n[train] {mode_label} results per fold")
    print(cv_df.to_string(index=False))
    print(f"\n[train] per-fold mean ± std  |  "
          f"acc {mean_row['accuracy']:.3f} ± {std_row['accuracy']:.3f}  |  "
          f"bal_acc {mean_row['balanced_accuracy']:.3f} ± {std_row['balanced_accuracy']:.3f}  |  "
          f"macro_f1 {mean_row['macro_f1']:.3f} ± {std_row['macro_f1']:.3f}")
    print(f"[train] POOLED held-out (HEADLINE)  |  acc {pooled_acc:.3f}  |  "
          f"bal_acc {pooled_bal:.3f}  |  macro_f1 {pooled_f1:.3f}")

    cw = classwise_accuracy_df(y_true, y_pred)
    cw.to_csv(OUT_CLASSWISE, index=False)
    print_classwise(cw)
    save_confusion_matrix(y_true, y_pred, OUT_CONFUSION,
                          f"{mode_label} — pooled held-out predictions")
    print(f"[train] cv metrics     → {OUT_CVMETRICS}")
    print(f"[train] classwise acc  → {OUT_CLASSWISE}")
    print(f"[train] confusion mat. → {OUT_CONFUSION}")
    print(f"[train] per-assembly   → {OUT_PERASM}")

    if USE_WANDB:
        import wandb
        wandb.summary.update({"pooled_bal_acc": pooled_bal,
                              "pooled_macro_f1": pooled_f1,
                              "pooled_acc": pooled_acc})
        imgs = {}
        if Path(OUT_CONFUSION).exists():
            imgs["confusion"] = wandb.Image(OUT_CONFUSION)
        if Path(OUT_CURVES).exists():
            imgs["curves"] = wandb.Image(OUT_CURVES)
        if imgs:
            wandb.log(imgs)
        wandb.finish()

    # ── Final deployment model: train on ALL assemblies (opt-in) ──────────────
    # It enters no reported metric — every number above comes from the fold models
    # on their held-out folds — so it is off unless FINAL_MODEL=1.
    if FINAL_MODEL:
        print(f"\n{'='*70}\n[train] training final model on ALL assemblies (deployment)")
        model, history, _, _ = train_model(list(ASSEMBLIES), [])
        save_model_artifacts(model, history, val_names=[])
    else:
        save_placeholder_artifacts()


# ─────────────────────────────────────────────────────────────────────────────
# Main: grouped k-fold CV  OR  LOAO  OR  single Train/Validation/Test split
# ─────────────────────────────────────────────────────────────────────────────
if CV_FOLDS >= 2:
    folds = make_group_kfold(list(ASSEMBLIES), CV_FOLDS, SPLIT_SEED)
    run_cv(folds, f"{CV_FOLDS}-fold grouped CV")

elif LOAO_CV:
    # One fold per design family (leave-one-family-out) when families are grouped.
    run_cv(list(group_units(ASSEMBLIES).values()),
           "LOFO-CV" if GROUP_FAMILIES else "LOAO-CV")

else:
    # ── Assembly-level Train / Validation / Test split (no leakage) ────────────
    train_names, val_names, test_names = make_assembly_splits(list(ASSEMBLIES))

    def _nparts(names):
        return sum(int(raw_data[a]["labels"].shape[0]) for a in names)
    n_tr, n_va, n_te = _nparts(train_names), _nparts(val_names), _nparts(test_names)
    n_all = n_tr + n_va + n_te

    print(f"\n{'='*70}")
    print(f"[train] Train/Val/Test split  "
          f"(assemblies {len(train_names)}/{len(val_names)}/{len(test_names)}  |  "
          f"parts {n_tr}/{n_va}/{n_te} = "
          f"{n_tr/n_all:.0%}/{n_va/n_all:.0%}/{n_te/n_all:.0%})")
    print(f"  train : {train_names}")
    print(f"  val   : {val_names}")
    print(f"  test  : {test_names}")

    # Warn if any class is absent from a split (would be unlearnable / unmeasurable)
    def _classes(names):
        s = set()
        for a in names:
            s.update(int(x) for x in raw_data[a]["labels"].tolist())
        return s
    tr_c, va_c, te_c = _classes(train_names), _classes(val_names), _classes(test_names)
    for split_name, present in (("TRAIN", tr_c), ("VAL", va_c), ("TEST", te_c)):
        missing = [le.classes_[c] for c in range(NUM_CLASSES) if c not in present]
        if missing:
            print(f"  [!] classes absent from {split_name}: {missing}")
    print(f"{'='*70}")

    # Scaler is fitted on TRAIN only; val is used to monitor during training.
    model, history, scaler, face_scaler = train_model(train_names, val_names)
    save_model_artifacts(model, history, val_names)

    # Metrics on validation and (held-out) test using the train-fitted scaler
    rows = []
    val_row,  _                    = metrics_row("validation", val_names,  model, scaler, face_scaler)
    test_row, (yt_test, yp_test)   = metrics_row("test",       test_names, model, scaler, face_scaler)
    for r in (val_row, test_row):
        if r is not None:
            rows.append(r)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT_CVMETRICS, index=False)

    # Classwise accuracy + confusion matrix on the held-out TEST set (= the result)
    cw = classwise_accuracy_df(yt_test, yp_test)
    cw.to_csv(OUT_CLASSWISE, index=False)
    save_confusion_matrix(yt_test, yp_test, OUT_CONFUSION, "Confusion matrix — test set")
    if len(yt_test):
        pd.DataFrame({"fold": "test", "y_true": yt_test, "y_pred": yp_test,
                      "true_label": [le.classes_[c] for c in yt_test],
                      "pred_label": [le.classes_[c] for c in yp_test]}).to_csv(OUT_PREDS, index=False)

    # Per-assembly metrics (accuracy over each assembly's own parts)
    pa = (per_assembly_rows(train_names, "train",      model, scaler, face_scaler)
          + per_assembly_rows(val_names,  "validation", model, scaler, face_scaler)
          + per_assembly_rows(test_names, "test",       model, scaler, face_scaler))
    pa_df = pd.DataFrame(pa)
    pa_df.to_csv(OUT_PERASM, index=False)

    print(f"\n[train] Metrics per split:")
    print(metrics_df.to_string(index=False))
    print(f"\n[train] classwise accuracy (TEST set):")
    print_classwise(cw)
    print(f"\n[train] Per-assembly metrics:")
    print(pa_df.to_string(index=False))
    print(f"[train] cv metrics     → {OUT_CVMETRICS}")
    print(f"[train] classwise acc  → {OUT_CLASSWISE}")
    print(f"[train] confusion mat. → {OUT_CONFUSION}")
    print(f"[train] per-assembly   → {OUT_PERASM}")

# Archive this run's metrics under EXPERIMENT_TAG (if set) for A/B comparison.
archive_experiment(EXPERIMENT_TAG)

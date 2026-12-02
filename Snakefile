"""
Snakemake pipeline – robot assembly GNN training
================================================

Rules (per assembly)
--------------------
  extract_properties  STEP → processed/properties.csv
  compute_distances   STEP → processed/distances.csv
  classify_contacts   STEP + distances.csv → processed/contacts.csv
  build_brep_graphs   STEP → processed/brep_graphs.pt

  build_param_graph   properties.csv + distances.csv + contacts.csv
                        + <assembly>.csv (labels) → processed/param_graph.pt
                                                   → processed/labels.pt

Final rule
----------
  train               all processed data → output/complete_checkpoint.pth

Usage
-----
  snakemake --cores 4                     # parallel assembly processing
  snakemake --cores 4 --forcerun train    # retrain without reprocessing data
  snakemake --cores 1 -np                 # dry-run, print commands
  snakemake --dag | dot -Tpng > dag.png   # visualise dependency graph
"""

import json
from pathlib import Path

configfile: "config.yaml"

ASSEMBLIES_DIR = Path(config["assemblies_dir"])
MODEL_DIR      = Path(config["model_dir"])


# ── Discover valid assemblies ─────────────────────────────────────────────────
def _find_step(folder):
    for ext in ("*.step", "*.stp", "*.STEP", "*.STP"):
        hits = list(Path(folder).glob(ext))
        if hits:
            return str(hits[0])
    return None

def _find_labels_csv(folder):
    hits = list(Path(folder).glob("*.csv"))
    return str(hits[0]) if hits else None

def _is_fully_processed(folder):
    """True if all processed outputs already exist (allows training without raw files)."""
    proc = Path(folder) / "processed"
    return all((proc / f).exists() for f in
               ("param_graph.pt", "brep_graphs.pt", "labels.pt"))

# Assemblies that have raw STEP + label CSV → can be (re-)processed from scratch
ASSEMBLIES_RAW = [
    d.name for d in sorted(ASSEMBLIES_DIR.iterdir())
    if d.is_dir()
    and not d.name.startswith(".")
    and _find_step(d) is not None
    and _find_labels_csv(d) is not None
]

# All usable assemblies: those with raw files OR already fully processed
ASSEMBLIES = [
    d.name for d in sorted(ASSEMBLIES_DIR.iterdir())
    if d.is_dir()
    and not d.name.startswith(".")
    and (d.name in ASSEMBLIES_RAW or _is_fully_processed(d))
]

# Regex used to restrict preprocessing wildcard rules to assemblies with raw files
_RAW_CONSTRAINT = "|".join(ASSEMBLIES_RAW) if ASSEMBLIES_RAW else "NOMATCH"

print(f"[Snakemake] Assemblies found: {ASSEMBLIES}")
print(f"[Snakemake] Assemblies with raw files: {ASSEMBLIES_RAW}")


# ── Helper functions for input rules ─────────────────────────────────────────
def step_file(wildcards):
    return _find_step(ASSEMBLIES_DIR / wildcards.assembly)

def labels_csv(wildcards):
    return _find_labels_csv(ASSEMBLIES_DIR / wildcards.assembly)

def processed(assembly, filename):
    return str(ASSEMBLIES_DIR / assembly / "processed" / filename)


# ─────────────────────────────────────────────────────────────────────────────
# Target rule
# ─────────────────────────────────────────────────────────────────────────────

rule all:
    input:
        str(MODEL_DIR / "complete_checkpoint.pth")


# ─────────────────────────────────────────────────────────────────────────────
# Rule 1 – Part properties  (volume, area, CoG, inertia, bbox)
# ─────────────────────────────────────────────────────────────────────────────

rule extract_properties:
    wildcard_constraints:
        assembly = _RAW_CONSTRAINT
    input:
        step   = step_file,
        labels = labels_csv
    output:
        props    = "data/RoCAD/{assembly}/processed/properties.csv",
        part_map = "data/RoCAD/{assembly}/processed/part_map.json"
    params:
        assembly = "{assembly}"
    script:
        "scripts/preprocessing/extract_properties.py"


# ─────────────────────────────────────────────────────────────────────────────
# Rule 2 – Pairwise distances  (BRepExtrema, O(n²))
# ─────────────────────────────────────────────────────────────────────────────

rule compute_distances:
    wildcard_constraints:
        assembly = _RAW_CONSTRAINT
    input:
        step   = step_file,
        labels = labels_csv,
        props  = "data/RoCAD/{assembly}/processed/properties.csv"
    output:
        dists = "data/RoCAD/{assembly}/processed/distances.csv"
    params:
        threshold = config["contact_threshold"]
    script:
        "scripts/preprocessing/compute_distances.py"


# ─────────────────────────────────────────────────────────────────────────────
# Rule 3 – Contact classification  (coincidence / contact)
# ─────────────────────────────────────────────────────────────────────────────

rule classify_contacts:
    wildcard_constraints:
        assembly = _RAW_CONSTRAINT
    input:
        step   = step_file,
        labels = labels_csv,
        dists  = "data/RoCAD/{assembly}/processed/distances.csv"
    output:
        contacts = "data/RoCAD/{assembly}/processed/contacts.csv"
    params:
        threshold = config["contact_threshold"]
    script:
        "scripts/preprocessing/classify_contacts.py"


# ─────────────────────────────────────────────────────────────────────────────
# Rule 4 – B-Rep graphs  (slowest rule – shape index per face)
# ─────────────────────────────────────────────────────────────────────────────

rule build_brep_graphs:
    wildcard_constraints:
        assembly = _RAW_CONSTRAINT
    input:
        step   = step_file,
        labels = labels_csv
    output:
        brep = "data/RoCAD/{assembly}/processed/brep_graphs.pt"
    params:
        n_grid = config["n_grid"]
    script:
        "scripts/preprocessing/build_brep_graphs.py"


# ─────────────────────────────────────────────────────────────────────────────
# Rule 5 – Assemble parameter graph + label tensor
# ─────────────────────────────────────────────────────────────────────────────

# With use_contacts: false the distance/contact files are not inputs, so their
# (expensive) rules are never scheduled.
# `--config use_contacts=false` arrives as the STRING "false" (bool("false") is
# True), so parse the value explicitly instead of calling bool() on it.
def _as_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"use_contacts: cannot read {v!r} as true/false")

USE_CONTACTS = _as_bool(config.get("use_contacts", True))
print(f"[Snakemake] use_contacts = {USE_CONTACTS}")
_CONTACT_INPUTS = ({"dists":    "data/RoCAD/{assembly}/processed/distances.csv",
                    "contacts": "data/RoCAD/{assembly}/processed/contacts.csv"}
                   if USE_CONTACTS else {})

rule build_param_graph:
    wildcard_constraints:
        assembly = _RAW_CONSTRAINT
    input:
        props    = "data/RoCAD/{assembly}/processed/properties.csv",
        labels   = labels_csv,
        part_map = "data/RoCAD/{assembly}/processed/part_map.json",
        **_CONTACT_INPUTS
    output:
        param  = "data/RoCAD/{assembly}/processed/param_graph.pt",
        labels = "data/RoCAD/{assembly}/processed/labels.pt"
    script:
        "scripts/preprocessing/build_param_graph.py"


# ─────────────────────────────────────────────────────────────────────────────
# Rule 6 – Training
# ─────────────────────────────────────────────────────────────────────────────

rule train:
    input:
        param  = expand("data/RoCAD/{a}/processed/param_graph.pt",  a=ASSEMBLIES),
        brep   = expand("data/RoCAD/{a}/processed/brep_graphs.pt",  a=ASSEMBLIES),
        labels = expand("data/RoCAD/{a}/processed/labels.pt",        a=ASSEMBLIES),
        hp     = "config/hyperparameters.json"
    output:
        checkpoint = str(MODEL_DIR / "complete_checkpoint.pth"),
        history    = str(MODEL_DIR / "training_history.csv"),
        encoder    = str(MODEL_DIR / "label_encoder.pkl"),
        cv_metrics = str(MODEL_DIR / "cv_metrics.csv"),
        classwise  = str(MODEL_DIR / "classwise_accuracy.csv"),
        confusion  = str(MODEL_DIR / "confusion_matrix.png"),
        per_asm    = str(MODEL_DIR / "per_assembly_metrics.csv")
    params:
        assemblies      = ASSEMBLIES,
        assemblies_dir  = str(ASSEMBLIES_DIR),
        model_dir       = str(MODEL_DIR),
        epochs          = config["epochs"],
        loao_cv         = config.get("loao_cv", False),
        val_frac        = config.get("val_frac", 0.15),
        test_frac       = config.get("test_frac", 0.15),
        split_seed      = config.get("split_seed", 42),
        val_assemblies  = config.get("val_assemblies", []),
        test_assemblies = config.get("test_assemblies", [])
    script:
        "scripts/training/train_model.py"

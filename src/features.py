"""
Model-side feature transforms shared by every consumer of the processed graphs
(scripts/training/train_model.py, scripts/training/pretrain_encoder.py), so pretraining and fine-tuning always
see the same inputs.

Feature version 2:
  * part features  : the axis-aligned bounding box (lx, ly, lz) is replaced by the
                     sorted extents along the principal inertia axes (e1, e2, e3);
                     the constant 'fixed' flag is gone. Stored layout = PART_COLS.
  * size features  : log1p before standardisation (volume spans 7 orders of
                     magnitude; raw z-scores put >95 % of parts within |z| < 0.25).
  * position       : gx, gy, gz are the CoG in the ASSEMBLY frame — not pose-
                     invariant, and always 0 in TMCAD. Dropped unless
                     use_position=True.
  * face features  : shape index signed by the face orientation and umbilic
                     points coded as +-1 (done at extraction, step_pipeline.py).
  * edge features  : log1p on length and curvature (curvature*lmax reaches 9e5);
                     the consumer standardises them per fold like the faces.

Graphs built before version 2 carry no marker; check_version() rejects them.
"""
import numpy as np

FEATURE_VERSION = 2

PART_COLS = ["volume", "area", "gx", "gy", "gz", "m1", "m2", "m3", "e1", "e2", "e3"]
_SIZE_IDX = [0, 1, 5, 6, 7, 8, 9, 10]          # volume, area, m1-m3, e1-e3
_POS_IDX  = [2, 3, 4]                           # gx, gy, gz

# Face-adjacency edge layout: [length_norm, is_closed, curvature_scaled x n_grid]
_EDGE_LOG_IDX = 0                               # length_norm; curvatures from col 2 on


def part_in_dim(use_position: bool = False) -> int:
    return len(PART_COLS) - (0 if use_position else len(_POS_IDX))


def part_features(x, use_position: bool = False) -> np.ndarray:
    """(n, 11) stored part features → model input (n, 8) or (n, 11), unscaled."""
    x = np.asarray(x, dtype=np.float64).copy()
    if x.ndim != 2 or x.shape[1] != len(PART_COLS):
        raise ValueError(f"expected {len(PART_COLS)} part columns {PART_COLS}, got shape "
                         f"{x.shape} — graphs predate feature version {FEATURE_VERSION}")
    x[:, _SIZE_IDX] = np.log1p(np.clip(x[:, _SIZE_IDX], 0.0, None))
    if not use_position:
        x = np.delete(x, _POS_IDX, axis=1)
    return x.astype(np.float32)


def edge_features(ea) -> np.ndarray:
    """Face-adjacency edge attributes → log1p on length and curvatures, unscaled.
    All transformed columns are non-negative by construction (a curvature
    magnitude and a length); is_closed (col 1) stays binary."""
    ea = np.asarray(ea, dtype=np.float64).copy()
    if ea.size:
        ea[:, _EDGE_LOG_IDX] = np.log1p(np.clip(ea[:, _EDGE_LOG_IDX], 0.0, None))
        ea[:, 2:] = np.log1p(np.clip(ea[:, 2:], 0.0, None))
    return ea.astype(np.float32)


def check_version(found, what: str) -> None:
    """Fail loudly on graphs extracted with an older feature definition."""
    found = int(found) if found is not None else 1
    if found != FEATURE_VERSION:
        raise SystemExit(
            f"{what}: feature version {found}, code expects {FEATURE_VERSION}. "
            f"Rebuild the processed graphs (snakemake --forcerun extract_properties "
            f"build_brep_graphs build_param_graph) and the TMCAD cache "
            f"(scripts/preprocessing/tmcad_preprocess.py) before training.")

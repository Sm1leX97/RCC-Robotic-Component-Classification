"""Train a run of the paper again with the settings of its run_config.json.

The scheduler is not stored in run_config.json and is read from the learning rate column of
cv_training_history.csv. The result is written to output/experiments/<tag>. Afterwards the
settings of the new run are compared with those of the stored run.

Usage (repository root):
  python scripts/training/run_from_config.py results/paper/v2t_p2_ls_s84
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = lambda v: "1" if v else "0"


def encoder(cfg):
    n = os.path.basename(cfg.get("pretrained_encoder") or "")
    return f"pretrained/{n}" if n else ""


def env_of(cfg, constant_lr):
    aug = cfg["augmentation"]
    e = dict(
        MPLBACKEND="Agg", GROUP_FAMILIES=B(cfg["group_families"]), CV_FOLDS=cfg["cv_folds"], EPOCHS=cfg["epochs"],
        NORMALIZE_FACES=B(cfg["normalize_faces"]), ABLATE_FACES=B(cfg["ablate_faces"]), SPLIT_MODEL=B(cfg["split_model"]),
        FACE_READOUT=B(cfg["face_readout"]), READOUT_MODE=cfg["readout_mode"], READOUT_MIN=B(cfg["readout_min"]),
        READOUT_BYPASS=B(cfg["readout_bypass"]), RAW_SKIP=B(cfg["raw_skip"]), TOPO_FEATURES=B(cfg["topo_features"]),
        PART_POSITION=B(cfg["part_position"]), NO_CONTACT=B(cfg["no_contact"]), CONTACT_REWIRE=B(cfg["contact_rewire"]),
        CONTACT_MODE=cfg["contact_mode"], CONTACT_DIM=cfg["contact_dim"], CONTACT_NO_ATTR=B(cfg["contact_no_attr"]),
        PRETRAINED_ENCODER=encoder(cfg), FREEZE_ENCODER=B(cfg["freeze_encoder"]), FREEZE_WARMUP=cfg["freeze_warmup"],
        ENCODER_LR_MULT=cfg["encoder_lr_mult"], HIDDEN_DIM=cfg["hidden_dim"], N_LAYERS=cfg["n_layers"], HEADS=cfg["heads"],
        DROPOUT=cfg["dropout"], LR=cfg["learning_rate"], WEIGHT_DECAY=cfg["weight_decay"], NO_SCHEDULER=B(constant_lr),
        USE_FOCAL=B(cfg["use_focal"]), FOCAL_GAMMA=cfg["focal_gamma"], USE_CLASS_WEIGHTS=B(cfg["use_class_weights"]),
        WEIGHT_SCHEME=cfg["weight_scheme"], LABEL_SMOOTHING=cfg["label_smoothing"],
        PART_SKIP=cfg["part_skip"] if cfg["part_skip"] != "none" else "0", HEAD=cfg["head"],
        PART_SCALARS=",".join(cfg["part_scalars"]), PART_BATCH=cfg["part_batch"], NESTED_CV=B(cfg["nested_cv"]),
        FINAL_MODEL=B(cfg["final_model"]), INNER_VAL_FRAC=cfg["inner_val_frac"], AUGMENT=B(aug["enabled"]),
        AUG_FEAT_MASK_P=aug["feat_mask_p"], AUG_SUBGRAPH_KEEP=aug["subgraph_keep"], AUG_FACE_MASK_P=aug["face_mask_p"],
        AUG_FACE_KEEP=aug["face_keep"], DROPEDGE=cfg["dropedge"], PARAM_GRAPH_FILE=cfg["param_graph_file"],
        BREP_FILE=cfg.get("brep_file", "brep_graphs.pt"), SPLIT_SEED=cfg["split_seed"])
    if cfg.get("part_weight") is not None:
        e["PART_WEIGHT"] = cfg["part_weight"]
    return {k: str(v) for k, v in e.items()}


def constant_lr_of(d):
    h = pd.read_csv(d / "cv_training_history.csv", usecols=["fold", "lr"])
    return bool((h.groupby("fold")["lr"].nunique() == 1).all())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="stored run folder")
    ap.add_argument("--tag", help="name of the new run (default: rerun_<run>)")
    ap.add_argument("--epochs", type=int, help="other number of epochs, for a quick test only")
    ap.add_argument("--print-only", action="store_true", help="print the settings without training")
    a = ap.parse_args()
    src = a.run.resolve(); os.chdir(ROOT)
    cfg = json.loads((src / "run_config.json").read_text())
    if cfg.get("feature_version") != 2:
        sys.exit(f"{src.name}: features version 1, cannot be repeated with this code")
    tag, const = a.tag or f"rerun_{src.name}", constant_lr_of(src)
    env = env_of(cfg, const); env["EXPERIMENT_TAG"] = tag
    if a.epochs: env["EPOCHS"] = str(a.epochs)
    if a.print_only:
        print("\n".join(f"{k}={v}" for k, v in sorted(env.items()))); return
    out = ROOT / "output" / "experiments" / tag
    if out.exists(): sys.exit(f"{out} exists")
    Path("output").mkdir(exist_ok=True)
    base = {k: v for k, v in os.environ.items() if k not in ("PART_WEIGHT", "MASK_TRIMMED")}
    subprocess.run(["snakemake", "--cores", "1", "--rerun-incomplete", "-f", "output/cv_metrics.csv", "--config",
                    f"epochs={env['EPOCHS']}", f"split_seed={cfg['split_seed']}", "use_contacts=false"],
                   env={**base, **env}, check=True)
    new = json.loads((out / "run_config.json").read_text())
    skip = {"experiment_tag", "pretrained_encoder"} | ({"epochs"} if a.epochs else set())
    diff = {k: (cfg.get(k), new.get(k)) for k in set(cfg) | set(new) if k not in skip and cfg.get(k) != new.get(k)}
    if encoder(cfg) != encoder(new): diff["pretrained_encoder"] = (encoder(cfg), encoder(new))
    if constant_lr_of(out) != const and not a.epochs: diff["scheduler"] = (const, constant_lr_of(out))
    print("settings:", diff or "identical to the stored run")
    if diff: sys.exit(1)


if __name__ == "__main__":
    main()

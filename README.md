# Geometric pretraining versus contact modelling for component classification

Code, runs and results of the paper "Towards Machine-Readable Assemblies: Geometric
Pretraining versus Contact Modelling for Component Classification" (60th CIRP Conference on
Manufacturing Systems, CIRP CMS 2027). The parts of 20 robotic assemblies (STEP files) are
classified into ten component classes with a graph neural network on the B-Rep faces and
parts. The part encoder of the modular network can be pretrained on single parts of TMCAD.

## Structure

| Folder | Content |
|---|---|
| `src/` | Modules: features, networks, STEP pipeline, design families of the folds |
| `scripts/preprocessing/` | STEP files to graphs, contact detection, TMCAD preprocessing |
| `scripts/training/` | Training, pretraining of the encoder, repetition of a stored run |
| `scripts/evaluation/` | Check of the paper values, the parameter counts and the dataset figures |
| `config/`, `config.yaml`, `Snakefile` | Settings and pipeline |
| `data/RoCAD/` | Labels, sources, licences and checksums of the robot models, no CAD data |
| `pretrained/` | Pretrained part encoder with history and validation results, TMCAD split |
| `results/runs.csv` | Every value of Tables 2 and 3 with its run and settings |
| `results/paper/` | Runs of the paper, one folder per run and seed |
| `results/baselines/` | UV-Net and Brep2Shape |
| `baselines/` | Own and modified code for UV-Net and Brep2Shape |

## Check of the results

```bash
python scripts/evaluation/verify_paper_values.py
python scripts/evaluation/count_parameters.py
python scripts/evaluation/paper_statistics.py
```

The first script recomputes every row of `results/runs.csv` from the stored predictions. It
needs neither CAD data nor a training. The values are computed on the pooled held out
predictions of the five design family folds per seed, followed by mean and standard deviation
over the seeds 84, 85 and 86. UV-Net and the fine-tuned Brep2Shape were trained with one seed.
The second script builds the own networks without data and counts their parameters. The flat
network always holds the convolution of the contact relation. Without contacts this relation
has no edges, so its parameters are not counted. The parameter counts of UV-Net and Brep2Shape
are those of the models in `baselines/`.

The third script recomputes the dataset figures of Sections 3.1 and 4.3 (solids, bearings,
parts, Table 1, distinct geometries, families, fold sizes, TMCAD split) and the contact
factors of Section 5. It needs the processed graphs, see Reproduction. The contact factor of
a class pair is the number of contacts between the two classes divided by the number expected
if the contact ends were paired at random, every part keeping its number of contacts, pooled
over all assemblies. With this definition gear and gear (5.30), gear and shaft (3.53) and
bearing and shaft (3.13) agree with the paper, as do screw and housing (1.93), screw and link
(1.68) and nut and screw (1.59). Nuts with links (1.47) and housings (0.21) and washers with
housings, links and screws (0.40 to 1.23) stay below the 1.6 to 1.9 stated in the paper.

## Files of a run

`run_config.json` (settings), `held_out_predictions.csv` (predictions and class
probabilities), `cv_metrics.csv` (metrics per fold), `cv_training_history.csv` (curves),
`classwise_accuracy.csv`, `per_assembly_metrics.csv` and two figures. `run_config.json` keeps
the original paths, so `model_robot/pretrained/` corresponds to `pretrained/` here. Model
weights of the cross validation folds were not stored.

## Names of the runs

A run folder is named `<run>_s<seed>`. The names consist of these elements.

| Element | Meaning |
|---|---|
| `v2f` / `v2t` | flat network / modular network |
| `lr2e-3`, `do02` | learning rate 2e-3, dropout 0.2 (all runs of the paper) |
| `ls` | label smoothing 0.1 in fine-tuning |
| `s_fin` | modular network trained from scratch, without label smoothing |
| `p2` | pretrained encoder `tmcad_encoder_v2_folded_lsfin` |
| `base` | pretrained encoder, without label smoothing in fine-tuning |
| `c`, `c_cat` | contacts in the flat network (fourth relation) / contact stage of the modular network |
| `rw` | contacts randomly rewired, every part keeps its number of contacts |
| `fin`, `finls` | flat network with contacts without / with label smoothing |

The settings of every run are in `results/runs.csv`. All runs use 150 epochs, Adam with weight
decay 5e-4, StepLR (factor 0.7 every 50 epochs), dropout 0.2, hidden width 64, one message
passing layer with two attention heads and the minimum in the readout.

## Results of the paper and their runs

### Table 2: Comparison with the baselines

| Row in the paper | Run | Bal. acc. | Macro-F1 | Params |
|---|---|---|---|---|
| Flat GNN, scratch | `v2f_lr2e-3_do02` | 0.632 ± 0.005 | 0.623 ± 0.011 | 67,914 |
| Flat GNN, scratch, contacts | `v2f_c_fin` | 0.633 ± 0.009 | 0.624 ± 0.016 | 76,682 |
| Modular GNN, pretrained | `v2t_p2_ls` | 0.656 ± 0.002 | 0.655 ± 0.006 | 72,074 |
| Modular GNN, pretrained, contacts | `v2t_p2_c_cat_ls` | 0.663 ± 0.005 | 0.653 ± 0.002 | 84,938 |
| UV-Net, scratch | `uvnet_scratch` | 0.471 | 0.462 | 1.33 M |
| UV-Net, pretrained | `uvnet_tmcad` | 0.494 | 0.470 | 1.33 M |
| Brep2Shape, fine-tuned | `brep2shape_finetuning` | 0.401 | 0.378 | 2.27 M |
| Brep2Shape, lin. probing | `brep2shape_linearprobing` | 0.344 ± 0.006 | 0.328 ± 0.008 | 2.27 M |

The flat network without contacts has 76,682 parameters, of which 8,768 belong to the unused
contact relation.

### Table 3: Ablation and contact controls

| Row in the paper | Run | Bal. acc. | Macro-F1 |
|---|---|---|---|
| Flat | `v2f_lr2e-3_do02` | 0.632 ± 0.005 | 0.623 ± 0.011 |
| Flat, LS | `v2f_lr2e-3_do02_ls` | 0.641 ± 0.001 | 0.635 ± 0.005 |
| Modular | `v2t_s_fin` | 0.641 ± 0.014 | 0.626 ± 0.013 |
| Modular, LS | `v2t_ls` | 0.645 ± 0.016 | 0.633 ± 0.022 |
| Modular, pretrained | `v2t_p2_base` | 0.648 ± 0.010 | 0.640 ± 0.016 |
| Modular, pretrained, LS | `v2t_p2_ls` | 0.656 ± 0.002 | 0.655 ± 0.006 |
| Flat, LS, contacts | `v2f_c_finls` | 0.659 ± 0.021 | 0.652 ± 0.016 |
| Flat, randomly rewired contacts | `v2f_c_rw_fin` | 0.631 ± 0.021 | 0.619 ± 0.006 |
| Modular, pretrained, LS, randomly rewired contacts | `v2t_p2_c_cat_rw_ls` | 0.638 ± 0.013 | 0.633 ± 0.013 |

## Setup

```bash
conda env create -f environment.yml
conda activate snakemake
```

The experiments used Python 3.11, PyTorch 2.10, PyTorch Geometric 2.7, pythonocc-core 7.9,
scikit-learn 1.8 and Snakemake 9.20.

## Data

The CAD files are not part of this repository. `data/RoCAD/sources.csv` lists source, licence,
file name and SHA-256 checksum of every STEP file. Put the STEP file of each robot into its
folder in `data/RoCAD/`. The labels refer to the order of the solids in exactly this file, so
compare the checksum first. Some sources may offer other versions or formats.

TMCAD can be downloaded from the repository of BRT (<https://github.com/Qiang-Zou/BRT>) and is
expected in `TMCAD/`, with one folder per class.

The folder of the robot `Dummy-Robot` was renamed after the runs. The stored results still use
the former name `Dummy-Robot_Arne`. The random rewiring of the contacts depends on the name of
the assembly, so `scripts/training/train_model.py` uses the value of the former name for this
folder and the rewired control runs stay the same.

## Reproduction

```bash
# graphs of the assemblies, without contact
for d in data/RoCAD/*/; do a=$(basename "$d")
  snakemake --cores 4 "data/RoCAD/$a/processed/param_graph.pt" "data/RoCAD/$a/processed/brep_graphs.pt" --config use_contacts=false
done
# contact detection (about 17 hours for all assemblies) and part graphs with contact
for d in data/RoCAD/*/; do a=$(basename "$d")
  snakemake --cores 4 "data/RoCAD/$a/processed/contacts.csv" --config use_contacts=false
done
python scripts/preprocessing/add_contact_edges.py

# TMCAD and pretraining of the encoder lsfin
python scripts/preprocessing/tmcad_preprocess.py --root TMCAD --out-dir pretrained/tmcad_shards_v2 --stems pretrained/tmcad_uvnet_stems.txt
python scripts/preprocessing/tmcad_preprocess.py --out-dir pretrained/tmcad_shards_v2 --out pretrained/tmcad_graphs_v2.pt --merge
python scripts/training/pretrain_encoder.py --data pretrained/tmcad_graphs_v2.pt --split-dir pretrained/tmcad_split_folded \
  --out output/tmcad_encoder_v2_folded_lsfin.pt --epochs 150 --batch-size 32 --no-early-stop --seed 84 \
  --lr 2e-3 --dropout 0.2 --weight-decay 5e-4 --label-smoothing 0.1 --readout-min --hidden-dim 64 --n-layers 1 --heads 2 --label-scheme 10

# repeat a run of the paper
python scripts/training/run_from_config.py results/paper/v2t_p2_ls_s84
```

`run_from_config.py` reads the settings from `run_config.json` and the scheduler from
`cv_training_history.csv`, trains the run again into `output/experiments/` and compares the
settings of both runs. Runs on the GPU of an Apple M4 are not bitwise reproducible, so a
repeated run gives close but not identical values.

## Baselines

UV-Net and Brep2Shape were trained on Kaggle. `baselines/` contains only own and modified
files, see the README files there. In the four `run_config.json` of Brep2Shape under
`results/baselines/` the user names in paths were replaced by `<user>`. Log files are not included.

## Licences

The code of this repository is licensed under the Apache License 2.0 (`LICENSE`), with two
exceptions. `baselines/uvnet/` contains modified files of UV-Net (MIT, `baselines/uvnet/LICENSE`).
`baselines/brep2shape/` uses BRT and may contain parts derived from it, so it is placed under
the GPLv3 (`baselines/brep2shape/LICENSE`). The licences of the robot models are listed in
`data/RoCAD/sources.csv`.

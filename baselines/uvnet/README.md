# UV-Net

Own and modified files for <https://github.com/AutodeskAILab/UV-Net> (MIT licence), based on
commit `91cc970`. To use them, clone UV-Net and copy this folder over it. Modified files:
`classification.py`, `uvnet/encoders.py`, `uvnet/models.py`. All other files are own files.

`results/baselines/uvnet/Scratch/provenance.json` stores checksums of the code of the run
without pretraining. The stored file `finetune_cv.py` differs from the version of this run,
which is no longer available. The other seven listed files are
identical. One of them, `datasets/base.py`, is an unchanged file of UV-Net and not contained here.

The reported values are those of `predictions_aggregated.csv` at epoch 150. The pretrained run
used the checkpoint `best_tmcad_loss.ckpt`.

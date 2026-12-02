# Brep2Shape

Own code for <https://github.com/thuml/Brep2Shape>, based on commit `ffb578a`. The files of
Brep2Shape itself are not contained. The preprocessing also needs
<https://github.com/Qiang-Zou/BRT> (GPLv3, commit `910ac5a`) in `external/BRT`. To use the
code, clone Brep2Shape and copy `robot/` and `kaggle/` into it. The fine-tuning starts from the
pretrained checkpoint published in the Brep2Shape repository.

The reported values are in `results/baselines/brep2shape/` (linear probing with the seeds 0, 1
and 2, full fine tuning with the seed 0).

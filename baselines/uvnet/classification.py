import argparse
import os
import pathlib
import sys
import time

import torch

# cuDNN's v8 backend emits "CUDNN_STATUS_NOT_SUPPORTED / Plan failed" for UV-Net's
# tiny 10x10 convs on the Kaggle T4 and then corrupts memory ("CUDA error:
# misaligned address" at the first optimizer step). The convs are small, so
# running them without cuDNN costs ~nothing. Disabled by default; set
# UVNET_DISABLE_CUDNN=0 to force cuDNN back on (e.g. to A/B test the cause).
if os.environ.get("UVNET_DISABLE_CUDNN", "1") != "0":
    torch.backends.cudnn.enabled = False

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger


class EpochPrinter(Callback):
    """One compact stdout line per epoch. Used instead of the Rich progress bar
    on non-interactive consoles (e.g. Kaggle), where the live bar re-renders
    thousands of lines and can overflow the output limit and kill the run."""

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics

        def g(k):
            v = m.get(k)
            return f"{v.item():.4f}" if v is not None else "n/a"

        print(
            f"[epoch {trainer.current_epoch:3d}/{trainer.max_epochs}] "
            f"train_loss={g('train_loss')} train_acc={g('train_acc')} "
            f"val_loss={g('val_loss')} val_acc={g('val_acc')}",
            flush=True,
        )

from datasets.solidletters import SolidLetters
from datasets.tmcad import TMCAD
from uvnet.models import Classification

parser = argparse.ArgumentParser("UV-Net solid model classification")
parser.add_argument(
    "traintest", choices=("train", "test"), help="Whether to train or test"
)
parser.add_argument(
    "--dataset", choices=("solidletters", "tmcad"), help="Dataset to train on"
)
parser.add_argument("--dataset_path", type=str, help="Path to dataset")
parser.add_argument(
    "--split_dir",
    type=str,
    default=None,
    help="Optional directory holding {train,val,test}.txt (e.g. a separate "
         "'uvnet_splits' dataset). If omitted, the splits are read from "
         "--dataset_path alongside the .bin graphs. Only used for TMCAD.",
)
parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
parser.add_argument(
    "--num_workers",
    type=int,
    default=0,
    help="Number of workers for the dataloader. NOTE: set this to 0 on Windows, any other value leads to poor performance",
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Checkpoint file to load weights from for testing",
)
parser.add_argument(
    "--experiment_name",
    type=str,
    default="classification",
    help="Experiment name (used to create folder inside ./results/ to save logs and checkpoints)",
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for reproducible pretraining",
)
parser.add_argument(
    "--checkpoint_dir",
    type=str,
    default="./checkpoints/pretrain",
    help="Directory to save best/last/intermediate checkpoints",
)
# Lightning 2.x removed Trainer.add_argparse_args, so the few Trainer knobs we
# need are declared explicitly. Defaults target native Apple-Silicon (CPU/MPS).
parser.add_argument("--max_epochs", type=int, default=100, help="Number of training epochs")
parser.add_argument(
    "--accelerator", type=str, default="cpu",
    help="Lightning accelerator: 'cpu', 'mps' (Apple GPU), 'gpu', or 'auto'",
)
parser.add_argument("--devices", type=int, default=1, help="Number of devices")
parser.add_argument("--precision", type=str, default="32-true",
                    help="Lightning precision, e.g. '16-mixed' for AMP/fp16 (faster on T4, keeps cuDNN off; use for TMCAD).")
parser.add_argument(
    "--augment", action="store_true",
    help="Random-rotation data augmentation on the TRAIN split (matches the "
         "original UV-Net paper; strongly recommended to curb overfitting on "
         "small pretraining sets like TMCAD). val/test stay un-augmented.",
)
parser.add_argument(
    "--progress_bar", choices=("auto", "on", "off"), default="auto",
    help="Live progress bar: 'on', 'off', or 'auto' (on only if stdout is a real "
         "terminal). Use 'off' on Kaggle/Colab, where the Rich bar floods the log.",
)
args = parser.parse_args()

results_path = (
    pathlib.Path(__file__).parent.joinpath("results").joinpath(args.experiment_name)
)
if not results_path.exists():
    results_path.mkdir(parents=True, exist_ok=True)

# Define a path to save the results based date and time. E.g.
# results/args.experiment_name/0430/123103
month_day = time.strftime("%m%d")
hour_min_second = time.strftime("%H%M%S")
checkpoint_dir = pathlib.Path(args.checkpoint_dir)
checkpoint_dir.mkdir(parents=True, exist_ok=True)
# Best-by-val_loss (clearly named) + last, saved to the requested checkpoint dir.
best_ckpt = ModelCheckpoint(
    monitor="val_loss",
    dirpath=str(checkpoint_dir),
    filename="best",
    save_last=True,
    save_top_k=1,
    mode="min",
)
# Best-by-val_acc (highest validation accuracy), saved alongside best-by-loss.
best_acc_ckpt = ModelCheckpoint(
    monitor="val_acc",
    dirpath=str(checkpoint_dir),
    filename="best_acc",
    save_top_k=1,
    mode="max",
)
# Intermediate checkpoints every 10 epochs.
periodic_ckpt = ModelCheckpoint(
    dirpath=str(checkpoint_dir),
    filename="epoch-{epoch:03d}",
    every_n_epochs=10,
    save_top_k=-1,
)

# Live progress bar control. 'auto' trusts stdout.isatty(), but that is
# unreliable on Kaggle/Colab (their !python subprocess reports a TTY), so those
# notebooks pass --progress_bar off explicitly. When the bar is off we append
# EpochPrinter for one compact line per epoch, so the Rich bar can't flood the
# log and abort the run mid-training.
if args.progress_bar == "on":
    show_bar = True
elif args.progress_bar == "off":
    show_bar = False
else:
    show_bar = sys.stdout.isatty()
callbacks = [best_ckpt, best_acc_ckpt, periodic_ckpt]
if not show_bar:
    callbacks.append(EpochPrinter())

trainer = Trainer(
    max_epochs=args.max_epochs,
    accelerator=args.accelerator,
    devices=args.devices,
    precision=args.precision,
    callbacks=callbacks,
    enable_progress_bar=show_bar,
    logger=[
        TensorBoardLogger(str(results_path), name=month_day, version=hour_min_second),
        # Plain metrics.csv for easy plotting (train_loss/val_loss/*_acc per epoch).
        CSVLogger(str(results_path), name=month_day, version=f"{hour_min_second}_csv"),
    ],
)

if args.dataset == "solidletters":
    Dataset = SolidLetters
elif args.dataset == "tmcad":
    Dataset = TMCAD
else:
    raise ValueError("Unsupported dataset")

if args.traintest == "train":
    # Train/val
    seed_everything(args.seed, workers=True)
    print(
        f"""
-----------------------------------------------------------------------------------
UV-Net Classification
-----------------------------------------------------------------------------------
Logs written to results/{args.experiment_name}/{month_day}/{hour_min_second}

To monitor the logs, run:
tensorboard --logdir results/{args.experiment_name}/{month_day}/{hour_min_second}

The trained model with the best validation loss will be written to:
{args.checkpoint_dir}/best.ckpt   (plus last.ckpt and epoch-XXX.ckpt intermediates)
-----------------------------------------------------------------------------------
    """
    )
    model = Classification(num_classes=Dataset.num_classes())
    # split_dir only applies to TMCAD (lets the .txt splits live in a separate
    # dataset while the .bin graphs stay in --dataset_path).
    split_kwargs = {"split_dir": args.split_dir} if args.dataset == "tmcad" else {}
    train_data = Dataset(root_dir=args.dataset_path, split="train", random_rotate=args.augment, **split_kwargs)
    val_data = Dataset(root_dir=args.dataset_path, split="val", **split_kwargs)
    train_loader = train_data.get_dataloader(
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = val_data.get_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    trainer.fit(model, train_loader, val_loader)
else:
    # Test
    assert (
        args.checkpoint is not None
    ), "Expected the --checkpoint argument to be provided"
    split_kwargs = {"split_dir": args.split_dir} if args.dataset == "tmcad" else {}
    test_data = Dataset(root_dir=args.dataset_path, split="test", **split_kwargs)
    test_loader = test_data.get_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    model = Classification.load_from_checkpoint(args.checkpoint)
    results = trainer.test(model=model, dataloaders=test_loader, verbose=False)
    print(
        f"Classification accuracy (%) on test set: {results[0]['test_acc'] * 100.0}"
    )

"""Model construction from the exported pretraining checkpoint."""
import argparse
import json
import os
import pathlib

import torch

import robot.dgl_compat  # noqa: F401  (must precede the models import)
from models.checkpoint import ENCODER_PREFIXES, _extract_module_state
from models.dual_classification import DualClassification
from models.pretraining import UVPointPrediction
from robot.common import REPO

CHECKPOINT_DIR = pathlib.Path(os.environ.get("BREP2SHAPE_CHECKPOINT_DIR", REPO / "checkpoints"))
STATE_DICT = CHECKPOINT_DIR / "pretrain_state_dict.pt"
META = CHECKPOINT_DIR / "pretrain_meta.json"

# Architecture arguments that must equal the pretraining run.
ARCH_KEYS = [
    "curve_emb_dim", "surface_emb_dim", "graph_emb_dim", "curve_hidden_dim",
    "surface_hidden_dim", "graph_hidden_dim", "edge_num_layers", "surface_num_layers",
    "graph_num_layers", "curve_num_heads", "surface_num_heads", "graph_num_heads",
    "dim_feedforward", "act", "add_positional_encoding", "use_node_bias", "use_edge_bias",
    "add_edge_to_graph", "use_class_token", "use_layer_norm", "norm_first",
]


def pretrain_meta():
    with META.open() as f:
        return json.load(f)


def classification_args(num_classes, dropout, attention_dropout, head_dropout,
                        use_checkpoint=False):
    pretrain = pretrain_meta()["pretrain_args"]
    args = {key: pretrain[key] for key in ARCH_KEYS}
    args.update(num_classes=num_classes, dropout=dropout,
                attention_dropout=attention_dropout, head_dropout=head_dropout,
                use_checkpoint=use_checkpoint)
    return argparse.Namespace(**args)


def build_classifier(args, load_pretrained=True):
    model = DualClassification(args)
    report = {}
    if load_pretrained:
        state_dict = torch.load(STATE_DICT, map_location="cpu", weights_only=True)
        for name, module in (("curve", model.curve_layer), ("surface", model.surface_layer),
                             ("graph", model.graph_layer)):
            state = _extract_module_state(state_dict, ENCODER_PREFIXES[name])
            if name == "graph":  # edge output head exists only in pretraining
                state = {k: v for k, v in state.items() if not k.startswith("edge_output_proj.")}
            result = module.load_state_dict(state, strict=False)
            report[name] = {"missing": list(result.missing_keys),
                            "unexpected": list(result.unexpected_keys)}
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(f"{name} encoder does not match the checkpoint: {report[name]}")
    return model, report


def build_pretraining_model():
    """The full pretraining model including both reconstruction heads."""
    args = argparse.Namespace(**pretrain_meta()["pretrain_args"])
    model = UVPointPrediction(args)
    state_dict = torch.load(STATE_DICT, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("model."): v for k, v in state_dict.items()})
    return model.eval()


def count_parameters(module, trainable_only=False):
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def enable_layer_checkpointing(model, active=True):
    """Recompute every transformer layer in the backward pass instead of storing it.

    Covers the edge and face tokenizers and the six dual blocks. The forward
    computation is unchanged (dropout RNG states are replayed), only the memory
    for stored activations drops to roughly that of one layer. With
    active=False the wrappers are installed but idle; switch them with
    set_layer_checkpointing(model, on).
    """
    model._layer_checkpointing = active
    import functools
    from torch.utils.checkpoint import checkpoint

    def checkpointed(module, *args, **kwargs):
        if model._layer_checkpointing and module.training and torch.is_grad_enabled():
            return checkpoint(module._plain_forward, *args, use_reentrant=False, **kwargs)
        return module._plain_forward(*args, **kwargs)

    layers = [*model.curve_layer.transformer_encoder.encoder.layers,
              *model.surface_layer.transformer_encoder.encoder.layers,
              *model.graph_layer.transformer_layers]
    for layer in layers:
        layer._plain_forward = layer.forward
        layer.forward = functools.partial(checkpointed, layer)
    return len(layers)


def set_layer_checkpointing(model, on):
    model._layer_checkpointing = on


LENGTH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)


def enable_length_bucketing(model):
    """Run the edge and face tokenizers on groups of similar sequence length.

    The tokenizers encode every edge and every face independently (key padding
    mask, positions counted from the start), so cutting the padding per group
    changes no output; it only removes work on padded tokens. Most edges have
    one Bezier segment but are otherwise padded to the longest one in the batch.
    """
    import functools

    def bucketed(module, control_pts, *per_row, mask_index):
        mask = per_row[mask_index].to(torch.bool)
        lengths = mask.sum(dim=1)
        if control_pts.shape[0] == 0:
            return module._unbucketed_forward(control_pts, *per_row)
        out = None
        lower = 0
        for upper in LENGTH_BUCKETS:
            rows = ((lengths > lower) & (lengths <= upper)).nonzero().squeeze(1)
            lower = upper
            if rows.numel() == 0:
                continue
            width = min(upper, control_pts.shape[1])
            result = module._unbucketed_forward(
                control_pts[rows, :width], *(t[rows, :width] for t in per_row))
            if out is None:
                out = result.new_empty((control_pts.shape[0], result.shape[1]))
            out[rows] = result
        remaining = (lengths > lower).nonzero().squeeze(1)
        if remaining.numel():
            out[remaining] = module._unbucketed_forward(control_pts[remaining],
                                                        *(t[remaining] for t in per_row))
        return out

    # curve: forward(control_pts, mask); surface: forward(control_pts, tri_normal, in_mask, padding_mask)
    for module, mask_index in ((model.curve_layer, 0), (model.surface_layer, 2)):
        module._unbucketed_forward = module.forward
        module.forward = functools.partial(bucketed, module, mask_index=mask_index)

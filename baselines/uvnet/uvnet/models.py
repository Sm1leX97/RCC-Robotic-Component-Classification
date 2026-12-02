import numpy as np
import pytorch_lightning as pl
import torchmetrics
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score

import uvnet.encoders


class _NonLinearClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.3):
        """
        A 3-layer MLP with linear outputs

        Args:
            input_dim (int): Dimension of the input tensor 
            num_classes (int): Dimension of the output logits
            dropout (float, optional): Dropout used after each linear layer. Defaults to 0.3.
        """
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn2 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=dropout)
        self.linear3 = nn.Linear(256, num_classes)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.kaiming_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, inp):
        """
        Forward pass

        Args:
            inp (torch.tensor): Inputs features to be mapped to logits
                                (batch_size x input_dim)

        Returns:
            torch.tensor: Logits (batch_size x num_classes)
        """
        x = F.relu(self.bn1(self.linear1(inp)))
        x = self.dp1(x)
        x = F.relu(self.bn2(self.linear2(x)))
        x = self.dp2(x)
        x = self.linear3(x)
        return x


###############################################################################
# Classification model
###############################################################################


class UVNetClassifier(nn.Module):
    """
    UV-Net solid classification model
    """

    def __init__(
        self,
        num_classes,
        crv_emb_dim=64,
        srf_emb_dim=64,
        graph_emb_dim=128,
        dropout=0.3,
    ):
        """
        Initialize the UV-Net solid classification model
        
        Args:
            num_classes (int): Number of classes to output
            crv_emb_dim (int, optional): Embedding dimension for the 1D edge UV-grids. Defaults to 64.
            srf_emb_dim (int, optional): Embedding dimension for the 2D face UV-grids. Defaults to 64.
            graph_emb_dim (int, optional): Embedding dimension for the graph. Defaults to 128.
            dropout (float, optional): Dropout for the final non-linear classifier. Defaults to 0.3.
        """
        super().__init__()
        self.curv_encoder = uvnet.encoders.UVNetCurveEncoder(
            in_channels=6, output_dims=crv_emb_dim
        )
        self.surf_encoder = uvnet.encoders.UVNetSurfaceEncoder(
            in_channels=7, output_dims=srf_emb_dim
        )
        self.graph_encoder = uvnet.encoders.UVNetGraphEncoder(
            srf_emb_dim, crv_emb_dim, graph_emb_dim,
        )
        self.clf = _NonLinearClassifier(graph_emb_dim, num_classes, dropout)

    def forward(self, batched_graph):
        """
        Forward pass

        Args:
            batched_graph (dgl.Graph): A batched DGL graph containing the face 2D UV-grids in node features
                                       (ndata['x']) and 1D edge UV-grids in the edge features (edata['x']).

        Returns:
            torch.tensor: Logits (batch_size x num_classes)
        """
        # NOTE: do NOT cast the graph to int32. The message passing is now pure
        # torch (gather / index_add_), whose CUDA kernels expect int64 index
        # tensors; int32 indices from graph.edges() trigger "misaligned address"
        # on the Kaggle T4. int64 is the default and is what works on CPU + GPU.
        # Input features
        input_crv_feat = batched_graph.edata["x"]
        input_srf_feat = batched_graph.ndata["x"]
        # Compute hidden edge and face features
        hidden_crv_feat = self.curv_encoder(input_crv_feat)
        hidden_srf_feat = self.surf_encoder(input_srf_feat)
        # Message pass and compute per-face(node) and global embeddings
        # Per-face embeddings are ignored during solid classification
        _, graph_emb = self.graph_encoder(
            batched_graph, hidden_srf_feat, hidden_crv_feat
        )
        # Map to logits
        out = self.clf(graph_emb)
        return out


class Classification(pl.LightningModule):
    """
    PyTorch Lightning module to train/test the classifier.
    """

    def __init__(self, num_classes):
        """
        Args:
            num_classes (int): Number of per-solid classes in the dataset
        """
        super().__init__()
        self.save_hyperparameters()
        self.model = UVNetClassifier(num_classes=num_classes)
        # torchmetrics >=0.11 requires an explicit task/num_classes.
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)

    def forward(self, batched_graph):
        logits = self.model(batched_graph)
        return logits

    def training_step(self, batch, batch_idx):
        inputs = batch["graph"].to(self.device)
        labels = batch["label"].to(self.device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        preds = F.softmax(logits, dim=-1)
        self.log("train_acc", self.train_acc(preds, labels), on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs = batch["graph"].to(self.device)
        labels = batch["label"].to(self.device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        preds = F.softmax(logits, dim=-1)
        self.log("val_acc", self.val_acc(preds, labels), on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def test_step(self, batch, batch_idx):
        inputs = batch["graph"].to(self.device)
        labels = batch["label"].to(self.device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("test_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        preds = F.softmax(logits, dim=-1)
        self.log("test_acc", self.test_acc(preds, labels), on_step=False, on_epoch=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters())
        return optimizer


###############################################################################
# Fine-tuning / transfer-learning classifier
###############################################################################


class FinetuneClassification(pl.LightningModule):
    """
    Classifier used for the two-stage transfer-learning experiment.

    It wraps the same ``UVNetClassifier`` backbone as ``Classification`` but:

    * Uses a fresh classification head sized to ``num_classes`` (10 for the robot
      parts). When transferring, the pretrained *backbone* weights are copied in
      and the head is left randomly initialised (i.e. the head is "replaced").
    * Supports a warm-up phase where the backbone is frozen (head-only training)
      for ``freeze_epochs`` epochs, after which the whole network is unfrozen and
      trained end-to-end.
    * Uses a configurable (typically lower than Stage-1) learning rate.
    * Reports accuracy, balanced accuracy and macro-F1 on val/test, which the
      original ``Classification`` module does not compute.

    The exact same module/config is used for Run A (transfer, ``pretrained_ckpt``
    set) and Run B (control, ``pretrained_ckpt=None``) so the comparison is fair.
    """

    def __init__(self, num_classes, lr=1e-4, freeze_epochs=5, pretrained_ckpt=None):
        super().__init__()
        self.save_hyperparameters()
        self.model = UVNetClassifier(num_classes=num_classes)
        if pretrained_ckpt is not None:
            self._load_pretrained_backbone(pretrained_ckpt)
        # Buffers for epoch-level metric computation.
        self._train_preds, self._train_labels = [], []
        self._val_preds, self._val_labels = [], []
        self._test_preds, self._test_labels = [], []

    # -- transfer-learning helpers -------------------------------------------
    def _backbone_modules(self):
        return [
            self.model.curv_encoder,
            self.model.surf_encoder,
            self.model.graph_encoder,
        ]

    def _load_pretrained_backbone(self, ckpt_path):
        """Copy backbone weights from a Stage-1 ``Classification`` checkpoint.

        The head (``model.clf.*``) is intentionally excluded so it stays freshly
        initialised at ``num_classes`` outputs (head replacement).
        """
        import os
        if not os.path.exists(ckpt_path):
            # Happens when re-instantiating via load_from_checkpoint on a machine
            # where the Stage-1 file is absent; the fine-tuned state_dict is loaded
            # afterwards anyway, so skipping the backbone copy here is safe.
            print(f"[FinetuneClassification] pretrained ckpt '{ckpt_path}' not found; "
                  "skipping backbone copy (fine-tuned weights will be loaded).")
            return
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        backbone_sd = {
            k: v for k, v in state_dict.items() if not k.startswith("model.clf.")
        }
        missing, unexpected = self.load_state_dict(backbone_sd, strict=False)
        # Everything under model.clf.* is expected to be "missing" here.
        non_head_missing = [k for k in missing if not k.startswith("model.clf.")]
        print(
            f"Loaded pretrained backbone from {ckpt_path}. "
            f"Head left randomly initialised. "
            f"(non-head missing keys: {non_head_missing}, unexpected: {list(unexpected)})"
        )

    def set_backbone_frozen(self, frozen: bool):
        for module in self._backbone_modules():
            for p in module.parameters():
                p.requires_grad = not frozen
            module.train(mode=not frozen)  # also stop BN running-stat updates

    def on_train_epoch_start(self):
        frozen = self.current_epoch < self.hparams.freeze_epochs
        self.set_backbone_frozen(frozen)
        self.log("backbone_frozen", float(frozen), on_step=False, on_epoch=True)

    # -- forward / steps ------------------------------------------------------
    def forward(self, batched_graph):
        return self.model(batched_graph)

    @staticmethod
    def _prep_inputs(batch, device):
        inputs = batch["graph"].to(device)
        labels = batch["label"].to(device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        return inputs, labels

    def training_step(self, batch, batch_idx):
        inputs, labels = self._prep_inputs(batch, self.device)
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        acc = (logits.argmax(dim=-1) == labels).float().mean()
        self.log("train_acc", acc, on_step=False, on_epoch=True, sync_dist=True)
        # metric-only accumulation (does not affect optimisation): lets the
        # training_history record train balanced-acc / macro-f1 per epoch.
        self._train_preds.append(logits.argmax(dim=-1).detach().cpu())
        self._train_labels.append(labels.detach().cpu())
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, labels = self._prep_inputs(batch, self.device)
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        self._val_preds.append(logits.argmax(dim=-1).detach().cpu())
        self._val_labels.append(labels.detach().cpu())
        return loss

    def test_step(self, batch, batch_idx):
        inputs, labels = self._prep_inputs(batch, self.device)
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("test_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        self._test_preds.append(logits.argmax(dim=-1).detach().cpu())
        self._test_labels.append(labels.detach().cpu())
        return loss

    # -- epoch-level metrics --------------------------------------------------
    def _compute_metrics(self, preds_list, labels_list, prefix):
        if len(preds_list) == 0:
            return
        preds = torch.cat(preds_list).numpy()
        labels = torch.cat(labels_list).numpy()
        acc = float((preds == labels).mean())
        bal_acc = float(balanced_accuracy_score(labels, preds))
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        self.log(f"{prefix}_acc", acc, prog_bar=True)
        self.log(f"{prefix}_balanced_acc", bal_acc, prog_bar=True)
        self.log(f"{prefix}_macro_f1", macro_f1, prog_bar=True)

    def on_train_epoch_end(self):
        self._compute_metrics(self._train_preds, self._train_labels, "train")
        self._train_preds, self._train_labels = [], []

    def on_validation_epoch_end(self):
        self._compute_metrics(self._val_preds, self._val_labels, "val")
        self._val_preds, self._val_labels = [], []

    def on_test_epoch_end(self):
        self._compute_metrics(self._test_preds, self._test_labels, "test")
        self._test_preds, self._test_labels = [], []

    def configure_optimizers(self):
        # All params are handed to Adam; frozen params simply receive no grads
        # while requires_grad is False, and start updating once unfrozen.
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        return optimizer


###############################################################################
# Segmentation model
###############################################################################


class UVNetSegmenter(nn.Module):
    """
    UV-Net solid face segmentation model
    """

    def __init__(
        self,
        num_classes,
        crv_in_channels=6,
        crv_emb_dim=64,
        srf_emb_dim=64,
        graph_emb_dim=128,
        dropout=0.3,
    ):
        """
        Initialize the UV-Net solid face segmentation model

        Args:
            num_classes (int): Number of classes to output per-face
            crv_in_channels (int, optional): Number of input channels for the 1D edge UV-grids
            crv_emb_dim (int, optional): Embedding dimension for the 1D edge UV-grids. Defaults to 64.
            srf_emb_dim (int, optional): Embedding dimension for the 2D face UV-grids. Defaults to 64.
            graph_emb_dim (int, optional): Embedding dimension for the graph. Defaults to 128.
            dropout (float, optional): Dropout for the final non-linear classifier. Defaults to 0.3.
        """
        super().__init__()
        # A 1D convolutional network to encode B-rep edge geometry represented as 1D UV-grids
        self.curv_encoder = uvnet.encoders.UVNetCurveEncoder(
            in_channels=crv_in_channels, output_dims=crv_emb_dim
        )
        # A 2D convolutional network to encode B-rep face geometry represented as 2D UV-grids
        self.surf_encoder = uvnet.encoders.UVNetSurfaceEncoder(
            in_channels=7, output_dims=srf_emb_dim
        )
        # A graph neural network that message passes face and edge features
        self.graph_encoder = uvnet.encoders.UVNetGraphEncoder(
            srf_emb_dim, crv_emb_dim, graph_emb_dim,
        )
        # A non-linear classifier that maps face embeddings to face logits
        self.seg = _NonLinearClassifier(
            graph_emb_dim + srf_emb_dim, num_classes, dropout=dropout
        )

    def forward(self, batched_graph):
        """
        Forward pass

        Args:
            batched_graph (dgl.Graph): A batched DGL graph containing the face 2D UV-grids in node features
                                       (ndata['x']) and 1D edge UV-grids in the edge features (edata['x']).

        Returns:
            torch.tensor: Logits (total_nodes_in_batch x num_classes)
        """
        # NOTE: do NOT cast the graph to int32. The message passing is now pure
        # torch (gather / index_add_), whose CUDA kernels expect int64 index
        # tensors; int32 indices from graph.edges() trigger "misaligned address"
        # on the Kaggle T4. int64 is the default and is what works on CPU + GPU.
        # Input features
        input_crv_feat = batched_graph.edata["x"]
        input_srf_feat = batched_graph.ndata["x"]
        # Compute hidden edge and face features
        hidden_crv_feat = self.curv_encoder(input_crv_feat)
        hidden_srf_feat = self.surf_encoder(input_srf_feat)
        # Message pass and compute per-face(node) and global embeddings
        node_emb, graph_emb = self.graph_encoder(
            batched_graph, hidden_srf_feat, hidden_crv_feat
        )
        # Repeat the global graph embedding so that it can be
        # concatenated to the per-node embeddings
        num_nodes_per_graph = batched_graph.batch_num_nodes().to(graph_emb.device)
        graph_emb = graph_emb.repeat_interleave(num_nodes_per_graph, dim=0).to(graph_emb.device)
        local_global_feat = torch.cat((node_emb, graph_emb), dim=1)
        # Map to logits
        out = self.seg(local_global_feat)
        return out


class Segmentation(pl.LightningModule):
    """
    PyTorch Lightning module to train/test the segmenter (per-face classifier).
    """

    def __init__(self, num_classes, crv_in_channels=6):
        """
        Args:
            num_classes (int): Number of per-face classes in the dataset
        """
        super().__init__()
        self.save_hyperparameters()
        self.model = UVNetSegmenter(num_classes, crv_in_channels=crv_in_channels)
        # Accumulate over the whole epoch ("part IoU") to account for rare
        # classes, rather than averaging per-batch. In torchmetrics >=0.11 the
        # metric object accumulates across steps and Lightning resets it each
        # epoch; IoU was renamed to JaccardIndex.
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes)
        self.val_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes)
        self.test_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes)

        self.train_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)

    def forward(self, batched_graph):
        logits = self.model(batched_graph)
        return logits

    def training_step(self, batch, batch_idx):
        inputs = batch["graph"].to(self.device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        labels = inputs.ndata["y"]
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        preds = F.softmax(logits, dim=-1)
        self.train_iou(preds, labels)
        self.train_accuracy(preds, labels)
        return loss

    def on_train_epoch_end(self):
        self.log("train_iou", self.train_iou.compute())
        self.log("train_accuracy", self.train_accuracy.compute())

    def validation_step(self, batch, batch_idx):
        inputs = batch["graph"].to(self.device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        labels = inputs.ndata["y"]
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        preds = F.softmax(logits, dim=-1)
        self.val_iou(preds, labels)
        self.val_accuracy(preds, labels)
        return loss

    def on_validation_epoch_end(self):
        self.log("val_iou", self.val_iou.compute())
        self.log("val_accuracy", self.val_accuracy.compute())

    def test_step(self, batch, batch_idx):
        inputs = batch["graph"].to(self.device)
        # .contiguous(): permute yields a non-contiguous view; feeding that to the
        # cuDNN conv on the T4 is part of the "misaligned address" trigger.
        inputs.ndata["x"] = inputs.ndata["x"].permute(0, 3, 1, 2).contiguous()
        inputs.edata["x"] = inputs.edata["x"].permute(0, 2, 1).contiguous()
        labels = inputs.ndata["y"]
        logits = self.model(inputs)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        self.log("test_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        preds = F.softmax(logits, dim=-1)
        self.test_iou(preds, labels)
        self.test_accuracy(preds, labels)

    def on_test_epoch_end(self):
        self.log("test_iou", self.test_iou.compute())
        self.log("test_accuracy", self.test_accuracy.compute())

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters())
        return optimizer

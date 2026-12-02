import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv
from torch_geometric.utils import scatter, softmax


# ─────────────────────────────────────────────────────────────────────────────
# FlatHeteroGNN — end-to-end heterogeneous GNN for assembly part classification
# ─────────────────────────────────────────────────────────────────────────────

class FlatHeteroGNN(nn.Module):
    """
    Flat heterogeneous GNN that jointly processes B-Rep faces and assembly parts.

    Node types
    ----------
        'face' : B-Rep face nodes (e.g. 103-dim shape-index features)
        'part' : assembly part nodes (e.g. 12-dim pose-invariant features)

    Edge types
    ----------
        ('face', 'adj',        'face')  – B-Rep face-adjacency (12-dim attr)
        ('face', 'belongs_to', 'part')  – face → owning part (no attr)
        ('part', 'contains',   'face')  – reverse direction (no attr)
        ('part', 'contact',    'part')  – assembly contact (2-dim attr)

    Returns logits of shape (n_parts, num_classes).
    """

    def __init__(self,
                 face_in_dim: int = 103,
                 part_in_dim: int = 12,
                 face_edge_dim: int = 12,
                 part_edge_dim: int = 2,
                 hidden_dim: int = 64,
                 heads: int = 4,
                 n_layers: int = 3,
                 dropout: float = 0.3,
                 num_classes: int = 12,
                 face_readout: bool = False,
                 readout_mode: str = "concat",
                 readout_bypass_attn: bool = False,
                 raw_skip: bool = False,
                 readout_min: bool = False):
        super().__init__()
        self.dropout = dropout
        self.face_readout = face_readout
        self.readout_mode = readout_mode
        # readout_min=True adds min-pooled faces: [part | mean | max | min], as the
        # PartEncoder readout of the split model (concat mode only).
        if readout_min and not (face_readout and readout_mode == "concat"):
            raise ValueError("readout_min needs face_readout=True and readout_mode='concat'")
        self.readout_min = readout_min
        # If True, the readout pools the ENCODER output (pre message-passing) face
        # embeddings — a direct path past the attention, preserving un-smoothed
        # per-face geometry. If False (default), it pools the post-attention faces.
        self.readout_bypass_attn = readout_bypass_attn
        # Raw-feature skip: additionally concatenate the mean+max pool of the RAW
        # (pre-encoder) face features (2*face_in_dim) to the readout before the MLP
        # head — a direct path to the hand-crafted geometry that a separability
        # probe (RandomForest) showed is highly discriminative for confused classes.
        self.raw_skip = raw_skip

        # Per-type encoders to a common hidden space
        self.face_enc = nn.Linear(face_in_dim, hidden_dim)
        self.part_enc = nn.Linear(part_in_dim, hidden_dim)

        # Stacked HeteroConv layers
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            conv = HeteroConv({
                ('face', 'adj', 'face'):
                    GATConv(hidden_dim, hidden_dim,
                            heads=heads, concat=False,
                            edge_dim=face_edge_dim,
                            dropout=dropout, add_self_loops=False),
                ('face', 'belongs_to', 'part'):
                    GATConv((hidden_dim, hidden_dim), hidden_dim,
                            heads=heads, concat=False,
                            dropout=dropout, add_self_loops=False),
                ('part', 'contains', 'face'):
                    GATConv((hidden_dim, hidden_dim), hidden_dim,
                            heads=heads, concat=False,
                            dropout=dropout, add_self_loops=False),
                ('part', 'contact', 'part'):
                    GATConv(hidden_dim, hidden_dim,
                            heads=heads, concat=False,
                            edge_dim=part_edge_dim,
                            dropout=dropout, add_self_loops=False),
            }, aggr='sum')
            self.convs.append(conv)

        # Face → part readout head (see forward()). Three modes for how each part's
        # face embeddings are aggregated and fused with the part embedding:
        #   'concat' : [part | mean | max]                     → classifier (3*H in)
        #              [part | mean | max | min] with readout_min (4*H in)
        #   'mlp'    : MLP([part | mean | max]) → common space  → classifier (H in)
        #   'attn'   : learned attention-pooling of faces, [part | attn_pool]  (2*H in)
        if not face_readout:
            cls_in = hidden_dim
        elif readout_mode == "concat":
            cls_in = hidden_dim * (4 if readout_min else 3)
        elif readout_mode == "mlp":
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim), nn.ELU(),
                nn.Linear(hidden_dim, hidden_dim))
            cls_in = hidden_dim
        elif readout_mode == "attn":
            self.attn_gate = nn.Linear(hidden_dim, 1)   # per-face relevance score
            cls_in = hidden_dim * 2
        else:
            raise ValueError(f"unknown readout_mode: {readout_mode!r}")

        if raw_skip:
            cls_in += 2 * face_in_dim   # raw mean+max pooled face features

        self.cls = nn.Sequential(
            nn.Linear(cls_in, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, data: HeteroData):
        x_dict = {
            'face': self.face_enc(data['face'].x),
            'part': self.part_enc(data['part'].x),
        }
        face_enc0 = x_dict['face']   # encoder output, kept for the bypass readout

        # Pre-collect edge_attr per edge-type (only those that have one).
        # HeteroConv routes matching kwargs to each underlying GATConv.
        edge_attr_dict = {}
        if 'edge_attr' in data[('face', 'adj', 'face')]:
            edge_attr_dict[('face', 'adj', 'face')] = \
                data[('face', 'adj', 'face')].edge_attr
        if 'edge_attr' in data[('part', 'contact', 'part')]:
            edge_attr_dict[('part', 'contact', 'part')] = \
                data[('part', 'contact', 'part')].edge_attr

        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict,
                          edge_attr_dict=edge_attr_dict)
            x_dict = {k: F.elu(v) for k, v in x_dict.items()}

        part_repr = x_dict['part']

        # Explicit face → part readout: pool each part's face embeddings (mean+max)
        # and concatenate to the part embedding. This gives the classifier a direct,
        # guaranteed view of the part's geometry, which a separability analysis showed
        # already discriminates otherwise-confused classes (e.g. screw/nut/washer).
        if self.face_readout or self.raw_skip:
            f2p = data[('face', 'belongs_to', 'part')].edge_index   # [2, E]: face, part
            face_idx, part_idx = f2p[0], f2p[1]
            n_parts = part_repr.size(0)

            if self.face_readout:
                # 'bypass' pools the pre-message-passing encoder output (ELU-activated
                # for consistency); otherwise the post-attention face embeddings.
                face_emb = F.elu(face_enc0) if self.readout_bypass_attn else x_dict['face']
                msg = face_emb[face_idx]
                if self.readout_mode == 'attn':
                    # Learned attention-pooling: the model weights each face by its
                    # relevance (segmented softmax over the faces of the same part).
                    score = self.attn_gate(msg).squeeze(-1)
                    alpha = softmax(score, part_idx, num_nodes=n_parts)
                    pooled = scatter(alpha.unsqueeze(-1) * msg, part_idx, dim=0,
                                     dim_size=n_parts, reduce='sum')
                    part_repr = torch.cat([part_repr, pooled], dim=1)
                else:
                    pooled_mean = scatter(msg, part_idx, dim=0, dim_size=n_parts, reduce='mean')
                    pooled_max  = scatter(msg, part_idx, dim=0, dim_size=n_parts, reduce='max')
                    pooled = [part_repr, pooled_mean, pooled_max]
                    if self.readout_min:
                        pooled.append(scatter(msg, part_idx, dim=0, dim_size=n_parts, reduce='min'))
                    cat = torch.cat(pooled, dim=1)
                    # 'mlp' fuses into a common embedding space; 'concat' feeds cat directly
                    part_repr = self.fusion(cat) if self.readout_mode == 'mlp' else cat

            if self.raw_skip:
                # Skip connection: mean+max pool of the RAW (pre-encoder) face
                # features, concatenated directly to the readout before the head.
                raw = data['face'].x[face_idx]
                raw_mean = scatter(raw, part_idx, dim=0, dim_size=n_parts, reduce='mean')
                raw_max  = scatter(raw, part_idx, dim=0, dim_size=n_parts, reduce='max')
                part_repr = torch.cat([part_repr, raw_mean, raw_max], dim=1)

        return self.cls(part_repr)


# ─────────────────────────────────────────────────────────────────────────────
# Split architecture: PartEncoder (pretrainable) + AssemblyGNN (contact head)
#
# Decouples the two concerns that FlatHeteroGNN entangles in one HeteroConv:
#   PartEncoder  – INTRA-part geometry only (no contact edges) → produces one
#                  embedding per part. Because it never looks beyond a single
#                  part, it can be pretrained on single-solid datasets and the
#                  weights transferred.
#   AssemblyGNN  – wraps the encoder and adds the INTER-part contact relation on
#                  top of the finished part embeddings, with a residual + gate so
#                  the context is optional (gate→0 degenerates to encoder-only).
# Hop count per relation is unchanged vs. the n_layers=1 baseline; only the order
# changes (contact now acts after the readout instead of alongside it).
# ─────────────────────────────────────────────────────────────────────────────

class PartEncoder(nn.Module):
    """Per-part geometry encoder — intra-part relations only.

    Returns one embedding per part of size `out_dim` = 3*hidden_dim
    ([part | mean-pooled faces | max-pooled faces]), or 4*hidden_dim with
    readout_min=True ([... | min-pooled faces]). Mean and max cannot see the
    concave end of a feature (the signed shape index is < 0 there) as directly as
    the minimum; the graph-free XGBoost baseline pools mean+max+min. The readout
    has no parameters, so a 3*hidden pretrained encoder loads unchanged.
    """

    INTRA_RELATIONS = (('face', 'adj', 'face'),
                       ('face', 'belongs_to', 'part'),
                       ('part', 'contains', 'face'))

    def __init__(self,
                 face_in_dim: int = 103,
                 part_in_dim: int = 12,
                 face_edge_dim: int = 12,
                 hidden_dim: int = 64,
                 heads: int = 2,
                 n_layers: int = 1,
                 dropout: float = 0.0,
                 readout_min: bool = False):
        super().__init__()
        self.face_enc = nn.Linear(face_in_dim, hidden_dim)
        self.part_enc = nn.Linear(part_in_dim, hidden_dim)
        self.readout_min = readout_min

        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(HeteroConv({
                ('face', 'adj', 'face'):
                    GATConv(hidden_dim, hidden_dim, heads=heads, concat=False,
                            edge_dim=face_edge_dim, dropout=dropout,
                            add_self_loops=False),
                ('face', 'belongs_to', 'part'):
                    GATConv((hidden_dim, hidden_dim), hidden_dim, heads=heads,
                            concat=False, dropout=dropout, add_self_loops=False),
                ('part', 'contains', 'face'):
                    GATConv((hidden_dim, hidden_dim), hidden_dim, heads=heads,
                            concat=False, dropout=dropout, add_self_loops=False),
            }, aggr='sum'))

        self.out_dim = hidden_dim * (4 if readout_min else 3)

    def embed(self, data: HeteroData) -> dict:
        """Face and part embeddings after the message passing (before the readout)."""
        x_dict = {
            'face': self.face_enc(data['face'].x),
            'part': self.part_enc(data['part'].x),
        }

        edge_attr_dict = {}
        if 'edge_attr' in data[('face', 'adj', 'face')]:
            edge_attr_dict[('face', 'adj', 'face')] = \
                data[('face', 'adj', 'face')].edge_attr

        # Only intra-part relations reach the encoder — the contact edges are
        # deliberately excluded so the encoder is valid for a single solid.
        edge_index_dict = {k: v for k, v in data.edge_index_dict.items()
                           if k in self.INTRA_RELATIONS}

        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
            x_dict = {k: F.elu(v) for k, v in x_dict.items()}
        return x_dict

    def forward(self, data: HeteroData) -> torch.Tensor:
        return self.readout(self.embed(data), data)

    def readout(self, x_dict: dict, data: HeteroData) -> torch.Tensor:
        # Readout: pool each part's face embeddings → the encoder's output
        f2p = data[('face', 'belongs_to', 'part')].edge_index
        face_idx, part_idx = f2p[0], f2p[1]
        n_parts = x_dict['part'].size(0)
        msg = x_dict['face'][face_idx]
        pooled_mean = scatter(msg, part_idx, dim=0, dim_size=n_parts, reduce='mean')
        pooled_max  = scatter(msg, part_idx, dim=0, dim_size=n_parts, reduce='max')
        pooled = [x_dict['part'], pooled_mean, pooled_max]
        if self.readout_min:
            pooled.append(scatter(msg, part_idx, dim=0, dim_size=n_parts, reduce='min'))
        return torch.cat(pooled, dim=1)


class AssemblyGNN(nn.Module):
    """PartEncoder + gated contact refinement + per-part classifier.

    The contact stage operates on finished part embeddings (not on raw part
    encodings as in FlatHeteroGNN) and is gated, so the model can learn to ignore
    it — the worst case degenerates to the encoder-only (no-contact) model.
    """

    def __init__(self,
                 face_in_dim: int = 103,
                 part_in_dim: int = 12,
                 face_edge_dim: int = 12,
                 part_edge_dim: int = 1,
                 hidden_dim: int = 64,
                 heads: int = 2,
                 n_layers: int = 1,
                 dropout: float = 0.0,
                 num_classes: int = 10,
                 use_contact: bool = True,
                 contact_mode: str = "gate",
                 contact_dim: int = None,
                 n_scalars: int = 0,
                 scalar_dim: int = 16,
                 readout_min: bool = False,
                 head: str = "mlp",
                 part_skip="none"):
        super().__init__()
        # part_skip (mlp head only): one more input directly before the classifier,
        # past the projection: cls input [h | s].
        #   'hp' : s = h_p, the part node after the message passing (the first block of
        #          the readout z; its content comes from the faces, the raw part
        #          features only steer the attention). True is accepted as 'hp'.
        #   'xp' : s = part_enc(x_p), the encoded RAW part features (log1p size,
        #          inertia, extents) before any message passing, without activation.
        part_skip = {True: "hp", False: "none", None: "none"}.get(part_skip, part_skip)
        if part_skip not in ("none", "hp", "xp"):
            raise ValueError(f"part_skip must be none, hp or xp, not {part_skip!r}")
        # head: what turns the encoder output into class logits.
        #   'mlp'    : readout z -> proj (Linear+ELU) -> [contact] -> Linear-ELU-Dropout-Linear
        #   'linear' : readout z -> Linear(out_dim, num_classes)        (no proj, no MLP)
        #   'gnn'    : no readout; one more message-passing step face -belongs_to-> part
        #              with num_classes output channels (GATConv, heads averaged) plus a
        #              root weight on the part's own embedding; its output are the logits
        # 'linear' and 'gnn' are contact-free and take no part scalars.
        if head not in ("mlp", "linear", "gnn"):
            raise ValueError(f"unknown head {head!r}")
        if head != "mlp" and (use_contact or n_scalars):
            raise ValueError(f"head={head!r} is only defined without contact and part scalars")
        if part_skip != "none" and head != "mlp":
            raise ValueError("part_skip is defined for head='mlp' only")
        if head == "gnn" and readout_min:
            raise ValueError("head='gnn' has no readout, so readout_min does not apply")
        self.head = head
        self.encoder = PartEncoder(face_in_dim=face_in_dim, part_in_dim=part_in_dim,
                                   face_edge_dim=face_edge_dim, hidden_dim=hidden_dim,
                                   heads=heads, n_layers=n_layers, dropout=dropout,
                                   readout_min=readout_min)
        # Adapts the (possibly pretrained) embedding to this task and keeps the
        # contact stage at hidden_dim instead of 3*hidden_dim.
        self.proj = nn.Linear(self.encoder.out_dim, hidden_dim) if head == "mlp" else None
        if head == "linear":
            self.lin_head = nn.Linear(self.encoder.out_dim, num_classes)
        elif head == "gnn":
            self.gnn_head = GATConv((hidden_dim, hidden_dim), num_classes, heads=heads,
                                    concat=False, dropout=dropout, add_self_loops=False)
            self.gnn_root = nn.Linear(hidden_dim, num_classes, bias=False)

        # contact_mode: how the contact message is combined with the part embedding.
        #   'gate'    : h + sigmoid(gate(h)) * ELU(msg)   (default, learned dampening)
        #   'concat'  : cat([h, ELU(msg)])  → classifier input 2*hidden (no gate)
        #   'add'     : h + ELU(msg)         (plain residual, no gate)
        #   'replace' : ELU(msg)             (context replaces the embedding)
        self.use_contact  = use_contact
        self.contact_mode = contact_mode
        # Contact output width. A bottleneck (< hidden) is only meaningful for
        # 'concat'; gate/add/replace operate in h's space and stay at hidden_dim.
        self.contact_dim = (contact_dim if (contact_mode == "concat" and contact_dim)
                            else hidden_dim)
        if use_contact:
            self.contact_conv = GATConv(hidden_dim, self.contact_dim, heads=heads,
                                        concat=False, edge_dim=part_edge_dim,
                                        dropout=dropout, add_self_loops=False)
            if contact_mode == "gate":
                self.gate = nn.Linear(hidden_dim, 1)   # per-part trust in the context

        cls_in = (hidden_dim + self.contact_dim
                  if (use_contact and contact_mode == "concat") else hidden_dim)
        # Late-fusion part scalars (size / contact descriptors): embedded and
        # concatenated before the classifier — no message passing.
        self.part_skip = part_skip
        if part_skip != "none":
            cls_in += hidden_dim
        self.n_scalars = n_scalars
        if n_scalars:
            self.scalar_enc = nn.Linear(n_scalars, scalar_dim)
            cls_in += scalar_dim
        self.cls = nn.Sequential(
            nn.Linear(cls_in, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        ) if head == "mlp" else None

    def forward(self, data: HeteroData) -> torch.Tensor:
        if self.head == "linear":
            return self.lin_head(self.encoder(data))
        if self.head == "gnn":
            x = self.encoder.embed(data)
            f2p = data[('face', 'belongs_to', 'part')].edge_index
            return (self.gnn_head((x['face'], x['part']), f2p)
                    + self.gnn_root(x['part']))

        x = self.encoder.embed(data)
        h = F.elu(self.proj(self.encoder.readout(x, data)))

        if self.use_contact:
            store = data[('part', 'contact', 'part')]
            edge_index = store.edge_index
            has_edges = edge_index.numel() > 0
            if has_edges:
                edge_attr = store.edge_attr if 'edge_attr' in store else None
                ctx = F.elu(self.contact_conv(h, edge_index, edge_attr=edge_attr))
            else:
                ctx = h.new_zeros(h.size(0), self.contact_dim)   # keeps concat dims consistent

            if self.contact_mode == "gate":
                if has_edges:
                    gate = torch.sigmoid(self.gate(h))
                    h = h + gate * ctx      # residual → context is additive/optional
            elif self.contact_mode == "add":
                h = h + ctx                 # plain residual, no gate
            elif self.contact_mode == "replace":
                if has_edges:
                    h = ctx
            elif self.contact_mode == "concat":
                h = torch.cat([h, ctx], dim=1)   # [P, 2*hidden] → classifier

        if self.part_skip == "hp":
            h = torch.cat([h, x['part']], dim=1)
        elif self.part_skip == "xp":
            h = torch.cat([h, self.encoder.part_enc(data['part'].x)], dim=1)
        if self.n_scalars:
            h = torch.cat([h, F.elu(self.scalar_enc(data['part'].s))], dim=1)

        return self.cls(h)


# ─────────────────────────────────────────────────────────────────────────────
# FocalLoss — robust to severe class imbalance
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal loss for multi-class classification under severe label imbalance.

    Downweights easy (high-confidence correct) examples by (1-p_t)^gamma so
    the gradient is dominated by hard / minority examples.  Combine with
    inverse-frequency class weights for best results.

    Parameters
    ----------
    gamma : float
        Focusing exponent. 0 = standard cross-entropy; 2 is a common default.
    weight : Tensor, optional
        Per-class weights (same semantics as torch.nn.CrossEntropyLoss weight).
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # p_t is taken from the UNWEIGHTED log-probability. The shortcut
        # pt = exp(-cross_entropy(..., weight=w)) would yield p_t**w_t, so the
        # modulating factor (1-p_t)**gamma would itself depend on the class
        # weight and apply the weighting twice.
        logp = F.log_softmax(logits, dim=-1).gather(
            1, targets.unsqueeze(1)).squeeze(1)
        pt   = logp.exp()
        loss = -((1.0 - pt) ** self.gamma) * logp
        if self.weight is None:
            return loss.mean()
        # Normalise by the sum of weights, like CrossEntropyLoss(reduction="mean").
        w = self.weight.gather(0, targets)
        return (w * loss).sum() / w.sum().clamp_min(1e-12)
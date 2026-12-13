"""SCGR: Spectral Contrastive Graph Refinement for EEG connectivity graphs.

Supervised pretraining only: train on the TRAIN partition of each CV fold.
Do not use the held-out TEST partition for pretraining or early stopping.

SCGR architecture (16 EEG nodes -> 120 edge features):
    Encoder        120 -> 512 -> 256 -> 128 -> 64
    Projection head  64 -> 64 -> 32
    Decoder          64 -> 128 -> 256 -> 512 -> 120

Signed PCC weights are retained by tanh reconstruction. Spectral analysis uses
absolute edge magnitudes to avoid negative graph degrees (a modeling choice).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def upper_triangle_indices(num_nodes: int, device=None):
    return torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)


def adjacency_to_vector(adj: torch.Tensor) -> torch.Tensor:
    if adj.ndim != 3 or adj.shape[-1] != adj.shape[-2]:
        raise ValueError("Expected adjacency tensor [batch, nodes, nodes].")
    idx = upper_triangle_indices(adj.shape[-1], adj.device)
    return adj[:, idx[0], idx[1]]


def vector_to_adjacency(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    n_edges = num_nodes * (num_nodes - 1) // 2
    if edges.ndim != 2 or edges.shape[1] != n_edges:
        raise ValueError(f"Expected edge tensor [batch, {n_edges}].")
    idx = upper_triangle_indices(num_nodes, edges.device)
    result = edges.new_zeros(edges.shape[0], num_nodes, num_nodes)
    result[:, idx[0], idx[1]] = edges
    result[:, idx[1], idx[0]] = edges
    return result


def compute_normalized_laplacian(adj: torch.Tensor, eps: float = 1e-8):
    """L = I - D^(-1/2) |A| D^(-1/2); self-loops are removed.

    This is the normalized Laplacian of the ABSOLUTE-WEIGHT graph, not the
    signed Laplacian. It is not intended to preserve edge polarity spectrally.
    Isolated nodes get inverse-square-root degree zero.
    """
    weights = 0.5 * (adj.abs() + adj.abs().transpose(-1, -2))
    weights = weights - torch.diag_embed(weights.diagonal(dim1=-2, dim2=-1))
    degrees = weights.sum(-1)
    inv = torch.where(degrees > eps, degrees.clamp_min(eps).rsqrt(), 0.0)
    normalized = inv.unsqueeze(-1) * weights * inv.unsqueeze(-2)
    identity = torch.eye(adj.size(-1), dtype=adj.dtype, device=adj.device)
    return identity.unsqueeze(0) - normalized


class SafeBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics on singleton training batches."""
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False,
                                self.momentum, self.eps)
        return super().forward(x)


class SCGRModel(nn.Module):
    """Encoder + supervised projection head + decoder for edge vectors."""
    def __init__(self, input_dim: int,
                 encoder_dims=(512, 256, 128, 64), projection_dim=32,
                 dropout_rate=0.5, graph_activation="tanh"):
        super().__init__()
        if not encoder_dims or any(x <= 0 for x in encoder_dims):
            raise ValueError("encoder_dims must contain positive dimensions.")
        if graph_activation not in ("tanh", "sigmoid", "identity"):
            raise ValueError("graph_activation: tanh, sigmoid, identity.")
        self.input_dim = input_dim
        self.encoder_dims = tuple(encoder_dims)
        self.latent_dim = encoder_dims[-1]
        self.graph_activation = graph_activation

        encoder = []
        current = input_dim
        for i, width in enumerate(encoder_dims):
            encoder.extend([nn.Linear(current, width), SafeBatchNorm1d(width), nn.GELU()])
            if i < len(encoder_dims) - 1 and dropout_rate > 0:
                encoder.append(nn.Dropout(dropout_rate))
            current = width
        self.encoder = nn.Sequential(*encoder)
        self.projection_head = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim), nn.GELU(),
            nn.Linear(self.latent_dim, projection_dim))

        decoder = []
        current = self.latent_dim
        for width in reversed(encoder_dims[:-1]):
            decoder.extend([nn.Linear(current, width), nn.GELU()])
            if dropout_rate > 0:
                decoder.append(nn.Dropout(dropout_rate))
            current = width
        decoder.append(nn.Linear(current, input_dim))
        self.decoder = nn.Sequential(*decoder)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection_head(z), p=2, dim=-1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        raw = self.decoder(z)
        if self.graph_activation == "tanh":
            return raw.tanh()
        if self.graph_activation == "sigmoid":
            return raw.sigmoid()
        return raw

    def forward(self, edge_vector: torch.Tensor):
        z = self.encoder(edge_vector)
        projection = self.project(z)
        reconstructed_edges = self.decode(z)
        return z, projection, reconstructed_edges

    def refine_adjacency(self, adj: torch.Tensor):
        return vector_to_adjacency(self.forward(adjacency_to_vector(adj))[2], adj.size(-1))


class SCGRRefiner(nn.Module):
    """Adapter for current models_GCN.py interface: forward(A) -> (A_hat, z).

    Pass hidden_layers=(512,256,128), latent_dim=64 for the reference scheme.
    """
    def __init__(self, num_nodes=16, hidden_layers=(512, 256, 128),
                 latent_dim=64, dropout=0.5, projection_dim=32,
                 graph_activation="tanh"):
        super().__init__()
        self.num_nodes = num_nodes
        self.register_buffer("tri_i", upper_triangle_indices(num_nodes)[0])
        self.register_buffer("tri_j", upper_triangle_indices(num_nodes)[1])
        self.model = SCGRModel(
            num_nodes * (num_nodes - 1) // 2,
            encoder_dims=tuple(hidden_layers) + (latent_dim,),
            projection_dim=projection_dim, dropout_rate=dropout,
            graph_activation=graph_activation)

    def forward(self, adj: torch.Tensor):
        if adj.ndim != 3 or adj.shape[1:] != (self.num_nodes, self.num_nodes):
            raise ValueError(f"Expected [batch,{self.num_nodes},{self.num_nodes}] adjacency.")
        sym = 0.5 * (adj + adj.transpose(-1, -2))
        edges = adjacency_to_vector(sym)
        z, _, refined_edges = self.model(edges)
        return vector_to_adjacency(refined_edges, self.num_nodes), z

    def refine_adjacency(self, adj: torch.Tensor):
        return self.forward(adj)[0]


def supervised_contrastive_loss(projections: torch.Tensor,
                                labels: torch.Tensor, temperature=0.1):
    """Supervised contrastive loss; exclude self-pairs and empty positives."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0.")
    if projections.shape[0] < 2:
        return projections.sum() * 0.0
    z = F.normalize(projections, p=2, dim=-1)
    labels = labels.reshape(-1)
    logits = (z @ z.T) / temperature
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    positives = labels[:, None].eq(labels[None, :]) & ~eye
    valid = positives.any(dim=1)
    if not valid.any():
        return z.sum() * 0.0
    logits = logits.masked_fill(eye, -torch.inf)
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    log_probs = torch.where(positives, log_probs, torch.zeros_like(log_probs))
    per_anchor = -(log_probs.sum(dim=1) / positives.sum(dim=1).clamp_min(1))
    return per_anchor[valid].mean()


def reconstruction_loss(original_edges, refined_edges):
    return F.mse_loss(refined_edges, original_edges)


def spectral_preservation_loss(original_adj: torch.Tensor,
                               refined_adj: torch.Tensor, spectral_k=5):
    """MSE of the first K non-trivial eigenvalues (indices 1..K)."""
    n = original_adj.shape[-1]
    if not 1 <= spectral_k <= n - 1:
        raise ValueError(f"spectral_k must lie in [1, {n-1}].")
    # Disable mixed precision because eigvalsh is sensitive to precision.
    with torch.autocast(device_type=original_adj.device.type, enabled=False):
        orig_lap = compute_normalized_laplacian(original_adj.float())
        ref_lap = compute_normalized_laplacian(refined_adj.float())
        eig_orig = torch.linalg.eigvalsh(orig_lap)[:, 1:spectral_k + 1].detach()
        eig_ref = torch.linalg.eigvalsh(ref_lap)[:, 1:spectral_k + 1]
        return F.mse_loss(eig_ref, eig_orig)


def scgr_losses(refiner: SCGRRefiner, graphs: torch.Tensor,
                labels: torch.Tensor, lambda_con=1.0, lambda_rec=1.0,
                lambda_spec=0.1, spectral_k=5, temperature=0.1,
                refined=None, z=None):
    """Return total, dict of unweighted component losses, refined adjacency.

    During fine-tuning, pass refined/z returned by the GCN to avoid a second
    forward pass and inconsistent dropout masks.
    """
    if (refined is None) != (z is None):
        raise ValueError("Provide both refined and z, or neither.")
    if refined is None:
        refined, z = refiner(graphs)
    orig_edges = adjacency_to_vector(0.5 * (graphs + graphs.transpose(-1, -2)))
    recon_edges = adjacency_to_vector(refined)
    projection = refiner.model.project(z)
    l_con = supervised_contrastive_loss(projection, labels, temperature)
    l_rec = reconstruction_loss(orig_edges, recon_edges)
    l_spec = spectral_preservation_loss(graphs, refined, spectral_k)
    total = lambda_con * l_con + lambda_rec * l_rec + lambda_spec * l_spec
    return total, {"contrastive": l_con, "reconstruction": l_rec,
                   "spectral": l_spec}, refined


def _one_epoch(refiner, loader, optimizer, device, loss_config):
    training = optimizer is not None
    refiner.train(training)
    totals = torch.zeros(4, dtype=torch.float64)
    count = 0
    with torch.enable_grad() if training else torch.no_grad():
        for _, labels, graphs in loader:
            labels = labels.to(device)
            graphs = graphs.to(device=device, dtype=torch.float32)
            if not torch.isfinite(graphs).all():
                raise ValueError("Graph batch contains NaN or Inf.")
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, parts, _ = scgr_losses(refiner, graphs, labels, **loss_config)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SCGR loss; check graphs / weights.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(refiner.parameters(), max_norm=5.0)
                optimizer.step()
            b = labels.numel()
            totals += torch.tensor([loss.item(), parts["contrastive"].item(),
                                    parts["reconstruction"].item(),
                                    parts["spectral"].item()], dtype=torch.float64) * b
            count += b
    if count == 0:
        raise ValueError("The dataloader is empty.")
    return dict(zip(("total", "contrastive", "reconstruction", "spectral"),
                    (totals / count).tolist()))


def SCGR(train_loader, num_nodes=16, epochs=30,
         hidden_layers=(512, 256, 128), latent_dim=64, dropout_rate=0.5,
         pretraining_lr=1e-3, pretraining_weight_decay=0.0,
         lambda_con=1.0, lambda_rec=1.0, lambda_spec=0.1,
         spectral_k=5, temperature=0.1, device=None, val_loader=None,
         projection_dim=32, graph_activation="tanh"):
    """Supervised SCGR pretraining; returns (trained_refiner, history).

    train_loader: training samples of the current CV fold ONLY.
    val_loader: optional INNER validation subset, never the outer test fold.
    History: list of dicts with epoch, train and optional validation metrics.

    The returned refiner.state_dict() loads into the current SCGR-enabled GCN
    if architecture options (layers, projection_dim, activation) match.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    refiner = SCGRRefiner(num_nodes, hidden_layers, latent_dim, dropout_rate,
                          projection_dim, graph_activation).to(device)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=pretraining_lr,
                                 weight_decay=pretraining_weight_decay)
    config = dict(lambda_con=lambda_con, lambda_rec=lambda_rec,
                  lambda_spec=lambda_spec, spectral_k=spectral_k,
                  temperature=temperature)
    history = []
    for epoch in range(1, epochs + 1):
        train_stats = _one_epoch(refiner, train_loader, optimizer, device, config)
        val_stats = (_one_epoch(refiner, val_loader, None, device, config)
                     if val_loader is not None else None)
        history.append({"epoch": epoch, "train": train_stats, "val": val_stats})
        line = (f"SCGR {epoch:03d}/{epochs} | train {train_stats['total']:.5f} "
                f"(con={train_stats['contrastive']:.5f}, "
                f"rec={train_stats['reconstruction']:.5f}, "
                f"spec={train_stats['spectral']:.5f})")
        if val_stats is not None:
            line += f" | val {val_stats['total']:.5f}"
        print(line)
    return refiner, history


def build_scgr_refiner(num_nodes=16, pretrained_state=None,
                       hidden_layers=(512, 256, 128), latent_dim=64,
                       dropout_rate=0.5, projection_dim=32,
                       graph_activation="tanh"):
    model = SCGRRefiner(num_nodes, hidden_layers, latent_dim, dropout_rate,
                        projection_dim, graph_activation)
    if pretrained_state is not None:
        model.load_state_dict(pretrained_state, strict=True)
    return model


# Backwards-compatible naming for the former project API.
supervised_contrastive = supervised_contrastive_loss
spectral_consistency = spectral_preservation_loss

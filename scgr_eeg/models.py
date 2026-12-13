"""SCGR (Spectral Contrastive Graph Refinement) + dense downstream GNNs (GCN / GAT / GraphSAGE).

Downstream GNNs are implemented in dense form so that the classification loss back-propagates
through the refined adjacency A_hat into the SCGR encoder/decoder (joint fine-tuning, Fig. B).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import supcon_loss, spectral_loss


def triu_index(n, device=None):
    return torch.triu_indices(n, n, offset=1, device=device)


def vec_u(A):
    i, j = triu_index(A.shape[-1], A.device)
    return A[..., i, j]


def unvec_u(e, n, diag=1.0):
    i, j = triu_index(n, e.device)
    A = e.new_zeros(e.shape[:-1] + (n, n))
    A[..., i, j] = e
    A = A + A.transpose(-1, -2)
    return A + diag * torch.eye(n, device=e.device)


def mlp(d_in, d_hid, d_out, dropout):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(d_hid, d_out))


class SCGR(nn.Module):
    def __init__(self, n_nodes=19, latent=32, hidden=256, dropout=0.2, signed=True,
                 lam_con=1.0, lam_rec=1.0, lam_spec=1.0, temperature=0.1, K=10,
                 subject_aware=True, n_bands=1):
        """n_bands > 1: multi-band input A of shape (B, n_bands, N, N); one joint latent z,
        band-wise reconstruction A_hat (B, n_bands, N, N)."""
        super().__init__()
        self.n, self.n_bands = n_nodes, n_bands
        m = n_bands * n_nodes * (n_nodes - 1) // 2
        self.encoder = mlp(m, hidden, latent, dropout)          # f_theta
        self.decoder = mlp(latent, hidden, m, dropout)          # g_phi
        self.signed = signed                                    # PCC in [-1,1] -> tanh, else sigmoid
        self.lam = dict(con=lam_con, rec=lam_rec, spec=lam_spec)
        self.temperature, self.K, self.subject_aware = temperature, K, subject_aware
        self.latent = latent

    def forward(self, A):
        e = vec_u(A)                                           # (B, [nb,] M)
        z = self.encoder(e.flatten(1))
        h = self.decoder(z).view_as(e)
        e_hat = torch.tanh(h) if self.signed else torch.sigmoid(h)
        return z, e_hat, unvec_u(e_hat, self.n)

    def loss(self, A, y, subject):
        z, e_hat, A_hat = self(A)
        parts = {}
        parts["con"] = supcon_loss(z, y, subject, self.temperature, self.subject_aware) \
            if self.lam["con"] > 0 else A.new_zeros(())
        parts["rec"] = F.mse_loss(e_hat, vec_u(A)) if self.lam["rec"] > 0 else A.new_zeros(())
        parts["spec"] = spectral_loss(A, A_hat, self.K, "abs" if self.signed else "relu") \
            if self.lam["spec"] > 0 else A.new_zeros(())
        total = sum(self.lam[k] * v for k, v in parts.items())
        return total, parts, A_hat, z


# ----------------------------------------------------------------------------- graph utilities
def prepare_adjacency(A, topk=None, self_loops=True):
    """Non-negative weights, optional differentiable top-k sparsification (per node), symmetric."""
    n = A.shape[-1]
    W = A.abs() * (1 - torch.eye(n, device=A.device))
    if topk is not None and topk < n - 1:
        thr = W.topk(topk, dim=-1).values[..., -1:].detach()
        mask = (W >= thr).float()
        mask = torch.maximum(mask, mask.transpose(-1, -2))
        W = W * mask
    if self_loops:
        W = W + torch.eye(n, device=A.device)
    return W


def sym_norm(W):
    d = W.sum(-1).clamp_min(1e-8).rsqrt()
    return d[..., :, None] * W * d[..., None, :]


class DenseGCNLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, H, W):
        return sym_norm(W) @ self.lin(H)


class DenseSAGELayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.self_lin, self.nb_lin = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False)

    def forward(self, H, W):
        n = W.shape[-1]
        Wn = W * (1 - torch.eye(n, device=W.device))
        agg = (Wn @ H) / Wn.sum(-1, keepdim=True).clamp_min(1e-8)
        return self.self_lin(H) + self.nb_lin(agg)


class DenseGATLayer(nn.Module):
    """GAT (Velickovic et al. 2018) restricted to the graph support, edge weight as log-bias."""

    def __init__(self, d_in, d_out, heads=4):
        super().__init__()
        assert d_out % heads == 0
        self.h, self.dh = heads, d_out // heads
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, H, W):
        B, n, _ = H.shape
        Z = self.lin(H).view(B, n, self.h, self.dh)
        s = (Z * self.a_src).sum(-1)                           # (B,n,h)
        t = (Z * self.a_dst).sum(-1)
        e = F.leaky_relu(s[:, :, None, :] + t[:, None, :, :], 0.2)   # (B,n,n,h)
        e = e + torch.log(W.clamp_min(1e-8))[..., None]
        e = e.masked_fill((W <= 0)[..., None], float("-inf"))
        att = torch.softmax(e, dim=2)
        out = torch.einsum("bijh,bjhd->bihd", att, Z).reshape(B, n, -1)
        return out + self.bias


class GNNClassifier(nn.Module):
    """Downstream GNN.

    * multi-band graphs (B, nb, N, N) are fused with learned band weights softmax(beta);
    * jk=True: jumping-knowledge readout over the input embedding and every layer, so that
      informative node features are not over-smoothed by message passing;
    * z_dim > 0: the SCGR graph embedding z is concatenated to the graph readout.
    """

    def __init__(self, in_feats, n_classes=2, hidden=64, layers=2, arch="gcn", dropout=0.3,
                 topk=8, n_bands=1, jk=False, z_dim=0):
        super().__init__()
        Layer = {"gcn": DenseGCNLayer, "sage": DenseSAGELayer, "gat": DenseGATLayer}[arch]
        self.jk = jk
        self.inp = nn.Linear(in_feats, hidden) if jk else None
        dims = ([hidden] if jk else [in_feats]) + [hidden] * layers
        self.layers = nn.ModuleList(Layer(dims[i], dims[i + 1]) for i in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        n_read = (layers + 1) if jk else 1
        self.z_dim = z_dim
        self.z_norm = nn.LayerNorm(z_dim) if z_dim else None
        self.head = nn.Sequential(nn.Linear(2 * hidden * n_read + z_dim, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        self.band_logits = nn.Parameter(torch.zeros(n_bands)) if n_bands > 1 else None
        self.topk = topk

    def fuse(self, A):
        if A.dim() == 4:
            w = torch.softmax(self.band_logits, 0)
            return (w[None, :, None, None] * A.abs()).sum(1)
        return A

    def forward(self, X, A, z=None):
        W = prepare_adjacency(self.fuse(A), self.topk)
        H = self.drop(F.gelu(self.inp(X))) if self.jk else X
        reads = [H] if self.jk else []
        for lay, nrm in zip(self.layers, self.norms):
            H_new = self.drop(F.gelu(nrm(lay(H, W))))
            H = H_new + H if (self.jk and H.shape == H_new.shape) else H_new
            reads.append(H)
        if not self.jk:
            reads = reads[-1:]
        g = torch.cat([torch.cat([h.mean(1), h.max(1).values], -1) for h in reads], -1)
        if self.z_dim:
            g = torch.cat([g, self.z_norm(z)], -1)
        return self.head(g)

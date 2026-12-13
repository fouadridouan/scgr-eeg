"""Losses of SCGR: supervised contrastive (subject-aware), reconstruction, spectral consistency."""
import torch
import torch.nn.functional as F


def supcon_loss(z, y, subject=None, temperature=0.1, subject_aware=True):
    """Supervised contrastive loss (Khosla et al., NeurIPS 2020), "L_out" formulation.

    subject_aware=True: positives must share the label AND come from a DIFFERENT subject.
    This prevents the encoder from minimising the loss by recognising the individual
    (several windows of the same recording are trivially similar), which would otherwise
    produce subject-identity features instead of disease features.
    Windows of the same subject are also removed from the negatives/denominator.
    """
    z = F.normalize(z, dim=1)
    n = z.shape[0]
    sim = z @ z.T / temperature
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    same_label = y[:, None] == y[None, :]
    if subject_aware and subject is not None:
        same_subj = subject[:, None] == subject[None, :]
        pos = same_label & ~same_subj
        valid = ~same_subj                      # denominator: other subjects only
    else:
        pos = same_label & ~eye
        valid = ~eye
    sim = sim.masked_fill(~valid, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    has = n_pos > 0
    if not has.any():
        return z.sum() * 0.0
    mean_log_pos = (log_prob.masked_fill(~pos, 0.0)).sum(1)[has] / n_pos[has]
    return -mean_log_pos.mean()


def normalized_laplacian_eigs(W, eps=1e-8):
    """Eigenvalues (ascending) of L = I - D^-1/2 W D^-1/2 for a batch of non-negative W (B,N,N)."""
    n = W.shape[-1]
    W = W * (1 - torch.eye(n, device=W.device))
    d = W.sum(-1).clamp_min(eps)
    dinv = d.rsqrt()
    L = torch.eye(n, device=W.device) - dinv[..., :, None] * W * dinv[..., None, :]
    L = 0.5 * (L + L.transpose(-1, -2))
    return torch.linalg.eigvalsh(L)


def spectral_loss(A, A_hat, K=10, transform="abs"):
    """L_spec = 1/K sum_{k=2}^{K+1} (lambda_k(A) - lambda_k(A_hat))^2.

    The normalized Laplacian needs non-negative weights; signed matrices (PCC) are mapped
    with `transform` ('abs' or 'relu') before the decomposition.
    """
    f = torch.abs if transform == "abs" else F.relu
    la = normalized_laplacian_eigs(f(A))[..., 1:K + 1]
    lh = normalized_laplacian_eigs(f(A_hat))[..., 1:K + 1]
    return ((la - lh) ** 2).mean()

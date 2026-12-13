"""GCN downstream model with one shared SCGR refiner per graph."""
import torch
from torch import nn
from torch.nn import functional as F
from pretraining import SCGRRefiner


def normalized_message_adjacency(adj, eps=1e-6):
    """GCN propagation: nonnegative |A| with self-loops, symmetric normalization."""
    weights = adj.abs()
    n = weights.shape[-1]
    weights = weights - torch.diag_embed(torch.diagonal(weights, dim1=-2, dim2=-1))
    weights = weights + torch.eye(n, device=adj.device, dtype=adj.dtype).unsqueeze(0)
    inv_sqrt = weights.sum(-1).clamp_min(eps).rsqrt()
    return inv_sqrt.unsqueeze(-1) * weights * inv_sqrt.unsqueeze(-2)


class GCN(nn.Module):
    def __init__(self, layer_sizes, dropout=0.5, readout='fc', num_classes=2,
                 num_nodes=16, ifTransAdj=True, TransAdj='norL',
                 embedding_hidden_layers=(240, 240), embedding_initial_weights=None,
                 embedding_if_finetune=True, latent_dim=64, projection_dim=32,
                 graph_activation="tanh", embedding_dropout=None):
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError('layer_sizes needs input and output dimensions')
        self.dropout = dropout
        self.readout = readout
        self.use_scgr = ifTransAdj
        self.graph_embedding = SCGRRefiner(num_nodes, embedding_hidden_layers,
                                           latent_dim, dropout if embedding_dropout is None else embedding_dropout,
                                           projection_dim, graph_activation) if ifTransAdj else None
        if self.graph_embedding is not None:
            if embedding_initial_weights is not None:
                self.graph_embedding.load_state_dict(embedding_initial_weights)
            for param in self.graph_embedding.parameters():
                param.requires_grad_(embedding_if_finetune)
        self.layers = nn.ModuleList([nn.Linear(a, b, bias=False)
                                     for a, b in zip(layer_sizes[:-1], layer_sizes[1:])])
        readout_dim = num_nodes * layer_sizes[-1] if readout == 'fc' else layer_sizes[-1]
        self.classifier = nn.Linear(readout_dim, num_classes)
        if readout not in ('fc', 'mean', 'sum', 'max'):
            raise ValueError(f'Unknown readout: {readout}')

    def forward(self, x, adj, return_aux=False):
        refined, z = self.graph_embedding(adj) if self.use_scgr else (adj, None)
        # This is normalized adjacency, not the normalized Laplacian I-D^-1/2 A D^-1/2.
        prop = normalized_message_adjacency(refined)
        for i, layer in enumerate(self.layers):
            x = prop @ layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        if self.readout == 'fc':
            x = x.reshape(x.size(0), -1)
        elif self.readout == 'mean':
            x = x.mean(1)
        elif self.readout == 'sum':
            x = x.sum(1)
        else:
            x = x.max(1).values
        logits = self.classifier(x)
        if return_aux:
            return logits, refined, z
        return logits

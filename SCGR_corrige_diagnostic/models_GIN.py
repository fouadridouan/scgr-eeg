"""Dense GIN classifier with a shared SCGR graph refiner."""
import torch
from torch import nn
from torch.nn import functional as F
from pretraining import SCGRRefiner


def gin_adjacency(adj, eps=1e-8):
    weights = adj.abs()
    weights = 0.5 * (weights + weights.transpose(-1, -2))
    weights = weights - torch.diag_embed(weights.diagonal(dim1=-2, dim2=-1))
    # Row normalization prevents exploding activations on dense EEG graphs.
    return weights / weights.sum(-1, keepdim=True).clamp_min(eps)


class GIN(nn.Module):
    def __init__(self, layer_sizes, dropout=0.5, readout='fc', num_classes=2,
                 num_nodes=16, ifTransAdj=True, TransAdj='A',
                 embedding_hidden_layers=(512, 256, 128), embedding_initial_weights=None,
                 embedding_if_finetune=True, latent_dim=64, projection_dim=32,
                 graph_activation='tanh', embedding_dropout=None):
        super().__init__()
        self.dropout, self.readout = dropout, readout
        self.graph_embedding = (SCGRRefiner(num_nodes, embedding_hidden_layers,
                                latent_dim, dropout if embedding_dropout is None else embedding_dropout,
                                projection_dim, graph_activation)
                                if ifTransAdj else None)
        if self.graph_embedding is not None:
            if embedding_initial_weights is not None:
                self.graph_embedding.load_state_dict(embedding_initial_weights)
            for param in self.graph_embedding.parameters():
                param.requires_grad_(embedding_if_finetune)
        self.eps = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(len(layer_sizes)-1)])
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, b))
            for a, b in zip(layer_sizes[:-1], layer_sizes[1:])])
        if readout not in ('fc', 'mean', 'sum', 'max'):
            raise ValueError('Invalid readout')
        self.classifier = nn.Linear(num_nodes * layer_sizes[-1] if readout == 'fc'
                                    else layer_sizes[-1], num_classes)

    def forward(self, x, adj, return_aux=False):
        refined, z = self.graph_embedding(adj) if self.graph_embedding is not None else (adj, None)
        prop = gin_adjacency(refined)
        for i, mlp in enumerate(self.layers):
            x = mlp((1 + self.eps[i]) * x + prop @ x)
            if i != len(self.layers)-1:
                x = F.dropout(F.relu(x), self.dropout, training=self.training)
        if self.readout == 'fc':
            x = x.reshape(x.shape[0], -1)
        elif self.readout == 'mean':
            x = x.mean(dim=1)
        elif self.readout == 'sum':
            x = x.sum(dim=1)
        else:
            x = x.max(dim=1).values
        logits = self.classifier(x)
        return (logits, refined, z) if return_aux else logits

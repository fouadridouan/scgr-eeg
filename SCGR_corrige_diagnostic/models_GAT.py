"""Dense multi-head GAT classifier with shared SCGR refinement.

Attention is masked using graph magnitudes; supports dense weighted connectomes.
"""
import torch
from torch import nn
from torch.nn import functional as F
from pretraining import SCGRRefiner


class DenseGraphAttention(nn.Module):
    def __init__(self, in_features, out_features, num_heads=4, dropout=0.5,
                 neighbor_rate=0.5, edge_bias=False):
        super().__init__()
        if not 0 < neighbor_rate <= 1:
            raise ValueError('neighbor_rate must be in (0,1]')
        self.heads, self.out_features = num_heads, out_features
        self.rate, self.dropout = neighbor_rate, dropout
        self.edge_bias = edge_bias
        # Optional, learnable positive scale for signed connectivity values.
        # Disabled by default so published runs remain reproducible.
        if edge_bias:
            self.raw_edge_scale = nn.Parameter(torch.tensor(0.54132485))
        self.proj = nn.Linear(in_features, num_heads * out_features, bias=False)
        self.attn_src = nn.Parameter(torch.empty(num_heads, out_features))
        self.attn_dst = nn.Parameter(torch.empty(num_heads, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x, adj):
        batch, nodes, _ = x.shape
        h = self.proj(x).reshape(batch, nodes, self.heads, self.out_features)
        src = (h * self.attn_src).sum(-1).permute(0, 2, 1)
        dst = (h * self.attn_dst).sum(-1).permute(0, 2, 1)
        scores = F.leaky_relu(src.unsqueeze(-1) + dst.unsqueeze(-2), 0.2)
        if self.edge_bias:
            edge_scale = F.softplus(self.raw_edge_scale)
            # B,1,N,N: preserves graph weights (and signs) in GAT attention.
            scores = scores + edge_scale * adj.unsqueeze(1)
        # Top-k edges by connectivity strength, plus each node's self-loop.
        magnitudes = adj.abs().clone()
        eye = torch.eye(nodes, dtype=torch.bool, device=x.device).unsqueeze(0)
        magnitudes = magnitudes.masked_fill(eye, float('inf'))
        k = min(nodes, max(1, int(round(self.rate * nodes))))
        selected = magnitudes.topk(k, dim=-1).indices
        mask = torch.zeros((batch, nodes, nodes), dtype=torch.bool, device=x.device)
        mask.scatter_(-1, selected, True)
        mask |= eye
        scores = scores.masked_fill(~mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = F.dropout(attn, self.dropout, training=self.training)
        h = h.permute(0, 2, 1, 3)
        return (attn @ h).mean(dim=1) + self.bias


class GAT(nn.Module):
    def __init__(self, layer_sizes, dropout=0.5, readout='fc', num_classes=2,
                 num_nodes=16, num_heads=4, ifTransAdj=True, TransAdj='A',
                 embedding_hidden_layers=(512, 256, 128), embedding_initial_weights=None,
                 embedding_if_finetune=True, neighbor_rate=0.5, latent_dim=64,
                 projection_dim=32, graph_activation='tanh',
                 embedding_dropout=None, edge_bias=False):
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
        self.layers = nn.ModuleList([
            DenseGraphAttention(a, b, num_heads, dropout, neighbor_rate, edge_bias=edge_bias)
            for a, b in zip(layer_sizes[:-1], layer_sizes[1:])])
        if readout not in ('fc', 'mean', 'sum', 'max'):
            raise ValueError('Invalid readout')
        self.classifier = nn.Linear(num_nodes * layer_sizes[-1] if readout == 'fc'
                                    else layer_sizes[-1], num_classes)

    def forward(self, x, adj, return_aux=False):
        refined, z = self.graph_embedding(adj) if self.graph_embedding is not None else (adj, None)
        for i, layer in enumerate(self.layers):
            x = layer(x, refined)
            if i != len(self.layers)-1:
                x = F.dropout(F.elu(x), self.dropout, training=self.training)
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

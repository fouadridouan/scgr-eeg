"""Command-line arguments and downstream GNN defaults for SCGR."""
import argparse


def parse_args_SCGR():
    p = argparse.ArgumentParser(description='SCGR + GCN / GIN / GAT')
    p.add_argument('--filepath', default='processed_data.h5')
    p.add_argument('--gnn_type', choices=['GCN', 'GIN', 'GAT', 'ALL'], default='GCN')
    p.add_argument('--graph_type', choices=['G_PCC', 'G_MSC', 'G_PLV'], default='G_PCC')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--n_splits', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no_pretrain', action='store_true', help='Baseline GNN without SCGR')
    p.add_argument('--pretraining_lr', type=float, default=0.001)
    p.add_argument('--pretraining_epochs', type=int, default=30)
    p.add_argument('--embeddings_layers', type=int, nargs='+', default=[512, 256, 128])
    p.add_argument('--latent_dim', type=int, default=64)
    p.add_argument('--projection_dim', type=int, default=32)
    p.add_argument('--embeddings_dropout_rate', type=float, default=0.5)
    p.add_argument('--pretraining_weight_decay', type=float, default=0.0)
    p.add_argument('--lambda_con', type=float, default=1.0)
    p.add_argument('--lambda_rec', type=float, default=1.0)
    p.add_argument('--lambda_spec', type=float, default=0.1)
    p.add_argument('--spectral_k', type=int, default=5)
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--alpha', type=float, default=0.1,
                   help='Weight of SCGR objective in fine-tuning')
    p.add_argument('--graph_activation', choices=['tanh', 'sigmoid', 'identity'], default='tanh')
    p.add_argument('--finetune_epochs', type=int, default=None)
    p.add_argument('--output', default='results/scgr_results.json')
    p.add_argument('--save_refiners', action='store_true')
    p.add_argument('--gat_edge_bias', action='store_true',
                   help='Use weighted signed edges in GAT attention (experimental)')
    p.add_argument('--neighbor_rate', type=float, default=None, help='GAT 0<rate<=1: 0.5 local, 1.0 global')
    return p.parse_args()


def get_model_params(gnn_type):
    shared = dict(learning_rate=0.001, epochs=50, layer_sizes=[10, 16, 4],
                  weight_decay=0.001, dropout=0.5, readout='fc',
                  embedding_if_finetune=True, finetune_lr=0.0005,
                  smoothing_rate=0.1)
    if gnn_type == 'GCN':
        return shared
    if gnn_type == 'GIN':
        return {**shared}
    if gnn_type == 'GAT':
        return {**shared, 'learning_rate': 0.005, 'weight_decay': 0.0005,
                'layer_sizes': [10, 16], 'heads': 4, 'Neighbor_rate': 0.5}
    raise ValueError(f'Unknown GNN type: {gnn_type}')

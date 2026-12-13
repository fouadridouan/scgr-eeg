"""SCGR supervised pretraining + GCN, GIN or GAT classification.

Use: python train.py --filepath processed_data.h5 --gnn_type ALL
Every outer CV fold receives a fresh SCGR model and downstream GNN.
Outer test labels are never used for pretraining/optimization/model selection.
"""
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, roc_auc_score
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from hyperparameters import get_model_params, parse_args_SCGR
from pretraining import SCGR, scgr_losses
from utils import load_data
from models_GCN import GCN
from models_GIN import GIN
from models_GAT import GAT


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(part, batch_size, shuffle):
    dataset = TensorDataset(part['features'], part['labels'], part['graphs'])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def label_smoothing_loss(logits, labels, smoothing):
    # Cross-entropy accepts any number of classes >= 2.
    return F.cross_entropy(logits, labels, label_smoothing=smoothing)


def build_gnn(gnn_type, params, args, num_nodes, num_features, num_classes, refiner):
    settings = dict(
        layer_sizes=[num_features] + list(params['layer_sizes'][1:]),
        dropout=params['dropout'], readout=params['readout'],
        num_classes=num_classes, num_nodes=num_nodes,
        ifTransAdj=(refiner is not None),
        embedding_hidden_layers=args.embeddings_layers,
        embedding_initial_weights=refiner.state_dict() if refiner is not None else None,
        embedding_if_finetune=params['embedding_if_finetune'],
        latent_dim=args.latent_dim,
        projection_dim=args.projection_dim,
        graph_activation=args.graph_activation,
        embedding_dropout=args.embeddings_dropout_rate,
    )
    if gnn_type == 'GCN':
        return GCN(**settings, TransAdj='norL')
    if gnn_type == 'GIN':
        return GIN(**settings)
    if gnn_type == 'GAT':
        return GAT(**settings, num_heads=params['heads'],
                   neighbor_rate=params['Neighbor_rate'],
                   edge_bias=args.gat_edge_bias)
    raise ValueError(gnn_type)


def train_epoch(model, loader, optimizer, device, params, args):
    model.train()
    total_loss, total_correct, n = 0., 0, 0
    for x, y, adj in loader:
        x, y, adj = x.to(device), y.to(device), adj.to(device)
        optimizer.zero_grad(set_to_none=True)
        if model.graph_embedding is not None and args.alpha != 0:
            logits, refined, z = model(x, adj, return_aux=True)
            scgr_loss, _, _ = scgr_losses(
                model.graph_embedding, adj, y,
                lambda_con=args.lambda_con, lambda_rec=args.lambda_rec,
                lambda_spec=args.lambda_spec, spectral_k=args.spectral_k,
                temperature=args.temperature, refined=refined, z=z)
        else:
            logits = model(x, adj)
            scgr_loss = logits.new_zeros(())
        loss = label_smoothing_loss(logits, y, params['smoothing_rate']) + args.alpha * scgr_loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite fine-tuning loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        b = y.numel()
        total_loss += loss.item() * b
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        n += b
    return {'loss': total_loss / n, 'accuracy': 100 * total_correct / n}


@torch.no_grad()
def evaluate(model, loader, device, smoothing, num_classes):
    model.eval()
    all_y, all_pred, all_probs = [], [], []
    total_loss, n = 0., 0
    for x, y, adj in loader:
        x, y, adj = x.to(device), y.to(device), adj.to(device)
        logits = model(x, adj)
        total_loss += label_smoothing_loss(logits, y, smoothing).item() * len(y)
        probs = logits.softmax(dim=-1)
        all_y.extend(y.cpu().tolist())
        all_pred.extend(probs.argmax(dim=-1).cpu().tolist())
        all_probs.append(probs.cpu().numpy())
        n += len(y)
    y, pred = np.asarray(all_y), np.asarray(all_pred)
    probabilities = np.concatenate(all_probs, axis=0)
    cm = confusion_matrix(y, pred, labels=np.arange(num_classes))
    metrics = dict(loss=total_loss/n,
                   accuracy=100*accuracy_score(y, pred),
                   sensitivity_macro=100*recall_score(y, pred, labels=np.arange(num_classes),
                                                      average='macro', zero_division=0),
                   confusion_matrix=cm.tolist())
    # For multiclass, specificity means one-vs-rest specificity averaged by class.
    specs = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specs.append(float(tn / (tn + fp)) if tn + fp > 0 else float('nan'))
    metrics['specificity_macro'] = 100 * float(np.nanmean(specs)) if not np.all(np.isnan(specs)) else float('nan')
    try:
        if num_classes == 2:
            metrics['auc'] = float(roc_auc_score(y, probabilities[:, 1]))
        else:
            metrics['auc'] = float(roc_auc_score(y, probabilities,
                                                   multi_class='ovr', average='macro',
                                                   labels=np.arange(num_classes)))
    except ValueError:
        metrics['auc'] = float('nan')
    return metrics


def summarize(results, key):
    values = np.asarray([r[key] for r in results], dtype=np.float64)
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {'mean': None, 'std': None}
    return {'mean': float(valid.mean()), 'std': float(valid.std())}


def main():
    args = parse_args_SCGR()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datasets = load_data(filepath=args.filepath, graph_type=args.graph_type,
                         n_splits=args.n_splits, seed=args.seed)
    num_nodes = datasets[0]['train']['graphs'].shape[-1]
    num_features = datasets[0]['train']['features'].shape[-1]
    num_classes = max(int(part['labels'].max()) for dataset in datasets
                      for part in dataset.values()) + 1
    if args.neighbor_rate is not None and not 0 < args.neighbor_rate <= 1:
        raise ValueError('--neighbor_rate must be in (0,1]')
    if num_classes < 2:
        raise ValueError('Expected at least two classes')
    if args.spectral_k > num_nodes-1:
        raise ValueError(f'spectral_k must be <= {num_nodes-1}')
    types = ['GCN', 'GIN', 'GAT'] if args.gnn_type == 'ALL' else [args.gnn_type]
    print(f'Device={device} | Graph={args.graph_type} | nodes={num_nodes} | '
          f'features={num_features} | classes={num_classes} | GNNs={types}')
    # Cache pretrained states per fold so ALL compares the same refinement initialization.
    pretrained = {}
    results = {}
    for fold, data in enumerate(datasets):
        set_seed(args.seed + fold)
        train_loader = make_loader(data['train'], args.batch_size, True)
        test_loader = make_loader(data['test'], args.batch_size, False)
        refiner = None
        if not args.no_pretrain:
            print(f'\nFold {fold+1}/{len(datasets)}: SCGR pretraining (training split only)')
            refiner, _ = SCGR(
                train_loader, num_nodes=num_nodes, epochs=args.pretraining_epochs,
                hidden_layers=tuple(args.embeddings_layers), latent_dim=args.latent_dim,
                projection_dim=args.projection_dim,
                dropout_rate=args.embeddings_dropout_rate,
                pretraining_lr=args.pretraining_lr,
                pretraining_weight_decay=args.pretraining_weight_decay,
                lambda_con=args.lambda_con, lambda_rec=args.lambda_rec,
                lambda_spec=args.lambda_spec, spectral_k=args.spectral_k,
                temperature=args.temperature, graph_activation=args.graph_activation,
                device=device)
            pretrained[fold] = copy.deepcopy(refiner.state_dict())
            if args.save_refiners:
                checkpoint_dir = Path(args.output).parent / 'refiners'
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                torch.save({'state_dict': {k: v.detach().cpu() for k, v in refiner.state_dict().items()},
                            'num_nodes': num_nodes, 'graph_type': args.graph_type,
                            'hidden_layers': args.embeddings_layers, 'latent_dim': args.latent_dim,
                            'projection_dim': args.projection_dim,
                            'dropout_rate': args.embeddings_dropout_rate,
                            'graph_activation': args.graph_activation,
                            'fold': fold}, checkpoint_dir / f'fold_{fold+1:02d}.pt')
        for gnn_type in types:
            set_seed(args.seed + fold + 1000)
            params = get_model_params(gnn_type)
            if gnn_type == 'GAT' and args.neighbor_rate is not None:
                params['Neighbor_rate'] = args.neighbor_rate
            model = build_gnn(gnn_type, params, args, num_nodes, num_features,
                              num_classes, refiner).to(device)
            if refiner is not None:
                model.graph_embedding.load_state_dict(pretrained[fold])
            graph_params = []
            other_params = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                (graph_params if name.startswith('graph_embedding.') else other_params).append(param)
            groups = [{'params': other_params, 'lr': params['learning_rate']}]
            if graph_params:
                groups.append({'params': graph_params, 'lr': params['finetune_lr']})
            optimizer = optim.Adam(groups, weight_decay=params['weight_decay'])
            epochs = args.finetune_epochs or params['epochs']
            print(f'\nFold {fold+1} | {gnn_type} | fine-tuning {epochs} epochs')
            for epoch in range(epochs):
                stats = train_epoch(model, train_loader, optimizer, device, params, args)
                print(f'  Epoch {epoch+1:03d}/{epochs}: '
                      f'train loss={stats["loss"]:.5f}, train accuracy={stats["accuracy"]:.2f}%')
            # Single held-out evaluation at the end, no test-based early stopping.
            metrics = evaluate(model, test_loader, device,
                               params['smoothing_rate'], num_classes)
            results.setdefault(gnn_type, []).append(metrics)
            print(f'  TEST: acc={metrics["accuracy"]:.2f}% | '
                  f'sens_macro={metrics["sensitivity_macro"]:.2f}% | '
                  f'spec_macro={metrics["specificity_macro"]:.2f}% | '
                  f'AUC={metrics["auc"]:.4f}')
    summary = {}
    for gnn_type, folds in results.items():
        summary[gnn_type] = {name: summarize(folds, name)
                             for name in ('accuracy', 'sensitivity_macro',
                                          'specificity_macro', 'auc')}
        print(f'\n{gnn_type} across {len(folds)} folds:')
        for metric, values in summary[gnn_type].items():
            print(f'  {metric}: {values["mean"]} +/- {values["std"]}')
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'config': vars(args), 'folds': results,
                               'summary': summary}, indent=2, allow_nan=True))
    print(f'\nResults saved: {out.resolve()}')


if __name__ == '__main__':
    main()

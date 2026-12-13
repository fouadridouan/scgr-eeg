"""Data loading and leakage-safe 10-fold splitting for EEG connectomes."""
import h5py
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def convert_labels_to_int(labels):
    """Map arbitrary numeric or string class labels to contiguous integers.

    Preserves preical=0 and ical=1 for the original binary task.
    """
    raw = np.asarray(labels).reshape(-1)
    decoded = [v.decode('utf-8').strip() if isinstance(v, bytes)
               else str(v).strip() for v in raw]
    if set(decoded).issubset({'preical', 'ical'}):
        mapping = {'preical': 0, 'ical': 1}
    else:
        try:
            ordered = sorted(set(decoded), key=lambda x: float(x))
        except ValueError:
            ordered = sorted(set(decoded))
        mapping = {v: i for i, v in enumerate(ordered)}
    return np.array([mapping[v] for v in decoded], dtype=np.int64)


def load_data(filepath='processed_data.h5', graph_type='G_PCC',
              if_normalized_adj=False, if_plot_adj=False, n_splits=10, seed=42):
    with h5py.File(filepath, 'r') as file:
        # Original stored shape: [samples, features, channels]
        features = np.transpose(file['node_features'][:], (0, 2, 1)).astype(np.float32)
        labels = convert_labels_to_int(file['labels'][:])
        groups = np.asarray(file['subject_id'][:]).reshape(-1) if 'subject_id' in file else None
        if graph_type not in file:
            raise ValueError(f'Graph type {graph_type!r} missing in {filepath}')
        graphs = np.asarray(file[graph_type][:], dtype=np.float32)
    if graphs.shape[1:] != (features.shape[1], features.shape[1]):
        raise ValueError(f'Graph shape {graphs.shape} inconsistent with features {features.shape}')
    if if_normalized_adj:
        raise ValueError('Do not normalize adjacency here: SCGR handles signed/weighted graphs.')
    graphs = np.nan_to_num(graphs, nan=0., posinf=0., neginf=0.)
    graphs = 0.5 * (graphs + np.swapaxes(graphs, -1, -2))
    idx = np.arange(graphs.shape[1])
    graphs[:, idx, idx] = 0.
    graphs = np.clip(graphs, -1., 1.)
    if if_plot_adj:
        import matplotlib.pyplot as plt
        plt.imshow(graphs[0], vmin=-1, vmax=1, cmap='coolwarm')
        plt.title(f'{graph_type} sample 0')
        plt.colorbar()
        plt.show()

    if groups is not None:
        if len(groups) != len(labels):
            raise ValueError('subject_id sample count does not match labels')
        if len(np.unique(groups)) < n_splits:
            raise ValueError('Too few unique subject_id groups for requested CV folds')
        print('Using StratifiedGroupKFold to prevent subject overlap between folds')
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = cv.split(features, labels, groups)
    else:
        print('WARNING: No subject_id in HDF5; sample-level CV may leak patient identity.')
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = cv.split(features, labels)
    datasets = []
    for train_idx, test_idx in splits:
        train_features = features[train_idx].copy()
        test_features = features[test_idx].copy()
        # Imputation and scaling fitted only on the training split (no leakage).
        d = features.shape[-1]
        flat_train = train_features.reshape(-1, d)
        flat_test = test_features.reshape(-1, d)
        flat_train[~np.isfinite(flat_train)] = np.nan
        flat_test[~np.isfinite(flat_test)] = np.nan
        medians = np.nanmedian(flat_train, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.)
        for flat in (flat_train, flat_test):
            missing = np.where(np.isnan(flat))
            flat[missing] = medians[missing[1]]
        scaler = StandardScaler().fit(flat_train)
        train_features = scaler.transform(flat_train).reshape(train_features.shape)
        test_features = scaler.transform(flat_test).reshape(test_features.shape)
        def pack(indices, x):
            return {'features': torch.from_numpy(x.astype(np.float32)),
                    'labels': torch.from_numpy(labels[indices].copy()),
                    'graphs': torch.from_numpy(graphs[indices].copy())}
        datasets.append({'train': pack(train_idx, train_features),
                         'test': pack(test_idx, test_features)})
    return datasets

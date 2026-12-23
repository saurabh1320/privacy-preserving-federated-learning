"""IID and class-wise Dirichlet client index partitioning."""

import numpy as np
import pandas as pd


def audit_client_partitions(client_indices: list[np.ndarray], n_samples: int) -> dict:
    """Assert disjoint client indices exhaust local training positions exactly once."""
    arrays = []
    for client, values in enumerate(client_indices, start=1):
        raw = np.asarray(values)
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"Client {client} indices must be integers.")
        arrays.append(raw.astype(np.int64, copy=False))
    for client, indices in enumerate(arrays, start=1):
        if indices.ndim != 1:
            raise ValueError(f"Client {client} indices must be one-dimensional.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Client {client} indices contain duplicates.")
        if np.any(indices < 0) or np.any(indices >= n_samples):
            raise ValueError(f"Client {client} indices fall outside the training array.")
    for i, left in enumerate(arrays):
        for j, right in enumerate(arrays[i + 1 :], start=i + 1):
            if np.intersect1d(left, right).size:
                raise ValueError(f"Client partitions {i + 1} and {j + 1} overlap.")
    combined = np.concatenate(arrays) if arrays else np.array([], dtype=np.int64)
    if len(combined) != n_samples or not np.array_equal(np.sort(combined), np.arange(n_samples)):
        raise ValueError("Client partitions must assign every training sample exactly once.")
    return {
        "training_rows": int(n_samples),
        "assigned_rows": int(len(combined)),
        "unique_assigned_rows": int(len(np.unique(combined))),
        "client_count": len(arrays),
        "pairwise_disjoint": True,
        "all_training_rows_assigned_once": True,
    }


def make_iid_clients(y: np.ndarray, n_clients: int = 3, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        splits = np.array_split(idx, n_clients)
        for client in range(n_clients):
            client_indices[client].extend(splits[client].tolist())
    return [np.array(sorted(indices), dtype=int) for indices in client_indices]


def make_dirichlet_clients(
    y: np.ndarray, n_clients: int = 3, alpha: float = 0.3, seed: int = 42
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        counts = (proportions * len(idx)).astype(int)
        counts[-1] = len(idx) - counts[:-1].sum()
        start = 0
        for client, count in enumerate(counts):
            client_indices[client].extend(idx[start : start + count].tolist())
            start += count
    return [np.array(sorted(indices), dtype=int) for indices in client_indices]


def describe_clients(client_indices: list[np.ndarray], y: np.ndarray) -> pd.DataFrame:
    class_names = np.unique(y)
    rows = []
    for client, indices in enumerate(client_indices):
        counts = np.bincount(y[indices], minlength=len(class_names))
        rows.append({"Client": client + 1, "Samples": len(indices), **{
            str(class_names[c]): int(counts[c]) for c in range(len(class_names))
        }})
    return pd.DataFrame(rows)

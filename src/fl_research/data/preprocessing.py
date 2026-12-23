"""Group-aware splitting and train-fitted preprocessing."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    feature_names: list[str]
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    label_encoder: LabelEncoder
    scaler: StandardScaler
    train_medians: pd.Series
    split_audit: dict


def audit_split_indices(train_indices, validation_indices, test_indices, n_rows: int) -> dict:
    """Assert split indices are in range, disjoint, and cover the modeling table."""
    splits = {}
    for name, values in (("train", train_indices), ("validation", validation_indices), ("test", test_indices)):
        raw = np.asarray(values)
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"{name} indices must be integers.")
        splits[name] = raw.astype(np.int64, copy=False)
    for name, indices in splits.items():
        if indices.ndim != 1:
            raise ValueError(f"{name} indices must be one-dimensional.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"{name} indices contain duplicates.")
        if np.any(indices < 0) or np.any(indices >= n_rows):
            raise ValueError(f"{name} indices fall outside the modeling table.")
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            if np.intersect1d(splits[left], splits[right]).size:
                raise ValueError(f"{left} and {right} split indices overlap.")
    combined = np.concatenate(list(splits.values()))
    if len(combined) != n_rows or not np.array_equal(np.sort(combined), np.arange(n_rows)):
        raise ValueError("Train, validation, and test indices must cover each modeling row once.")
    return {
        "modeling_rows": int(n_rows),
        "train_rows": int(len(splits["train"])),
        "validation_rows": int(len(splits["validation"])),
        "test_rows": int(len(splits["test"])),
        "pairwise_disjoint": True,
        "all_rows_assigned_once": True,
    }


def prepare_data(
    data: pd.DataFrame,
    *,
    target: str = "final_result",
    group: str = "id_student",
    seed: int = 42,
) -> PreparedData:
    """Reproduce the notebook's 60/20/20 grouped split and train-only transforms."""
    X_raw = data.drop(columns=[target, group])
    y_text = data[target].astype(str)
    groups = data[group].values
    X_all = pd.get_dummies(X_raw, dummy_na=True)
    X_all = X_all.replace([np.inf, -np.inf], np.nan)
    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(y_text)

    first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trainval_idx, test_idx = next(first.split(X_all, y_all, groups))
    trainval_groups = groups[trainval_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
    train_relative, val_relative = next(
        second.split(X_all.iloc[trainval_idx], y_all[trainval_idx], trainval_groups)
    )
    train_idx = trainval_idx[train_relative]
    val_idx = trainval_idx[val_relative]
    split_audit = audit_split_indices(train_idx, val_idx, test_idx, len(data))

    X_train = X_all.iloc[train_idx].copy()
    X_val = X_all.iloc[val_idx].copy()
    X_test = X_all.iloc[test_idx].copy()
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(X_train).astype(np.float32)
    x_val = scaler.transform(X_val).astype(np.float32)
    x_test = scaler.transform(X_test).astype(np.float32)
    return PreparedData(
        x_train, x_val, x_test,
        y_all[train_idx], y_all[val_idx], y_all[test_idx],
        list(label_encoder.classes_), list(X_all.columns),
        train_idx, val_idx, test_idx, label_encoder, scaler, train_medians, split_audit,
    )

"""Federated multiclass softmax model and notebook-compatible local training."""

import numpy as np
import pandas as pd

from ..evaluation import evaluate_model


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X, np.ones((len(X), 1), dtype=np.float32)], axis=1)


def cross_entropy_loss(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean negative log-likelihood for a global-model snapshot; diagnostic only."""
    chosen = probabilities[np.arange(len(y)), y]
    return float(-np.log(np.clip(chosen, 1e-12, 1.0)).mean())


def local_train(
    X: np.ndarray,
    y: np.ndarray,
    global_W: np.ndarray,
    *,
    n_classes: int,
    epochs: int = 2,
    learning_rate: float = 0.05,
    method: str = "fedavg",
    mu: float = 0.06,
) -> np.ndarray:
    Xb = add_bias(X)
    W = global_W.copy()
    Y = np.eye(n_classes, dtype=np.float32)[y]
    for _ in range(epochs):
        probs = softmax(Xb @ W)
        grad = (Xb.T @ (probs - Y)) / max(len(y), 1)
        grad[:-1] += 1e-4 * W[:-1]
        if method.lower() == "fedprox":
            grad += mu * (W - global_W)
        W -= learning_rate * grad
    return W


def fed_train(
    X: np.ndarray,
    y: np.ndarray,
    clients: list[np.ndarray],
    *,
    method: str = "fedavg",
    rounds: int = 35,
    local_epochs: int = 2,
    learning_rate: float = 0.05,
    mu: float = 0.06,
    dropout_rate: float = 0.0,
    compression: bool = False,
    min_active_clients: int = 2,
    seed: int = 42,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Run simulated client updates and sample-weighted delta aggregation."""
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    W = np.zeros((X.shape[1] + 1, n_classes), dtype=np.float32)
    history = []
    communication_bytes = 0
    for rnd in range(rounds):
        active = [k for k in range(len(clients)) if rng.random() >= dropout_rate]
        if len(active) < min_active_clients:
            active = list(rng.choice(len(clients), size=min_active_clients, replace=False))
        updates, weights, participating_client_ids = [], [], []
        for k in active:
            idx = clients[k]
            if len(idx) == 0:
                continue
            local_W = local_train(
                X[idx], y[idx], W, n_classes=n_classes, epochs=local_epochs,
                learning_rate=learning_rate, method=method, mu=mu,
            )
            delta = local_W - W
            if compression:
                scale = max(float(np.max(np.abs(delta))) / 127.0, 1e-12)
                q = np.clip(np.round(delta / scale), -127, 127).astype(np.int8)
                delta_hat = q.astype(np.float32) * scale
                communication_bytes += q.nbytes + 4
            else:
                delta_hat = delta
                communication_bytes += delta.nbytes
            updates.append(delta_hat)
            weights.append(len(idx))
            participating_client_ids.append(k + 1)
        if not updates:
            continue
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.sum()
        aggregate = sum(weight * update for weight, update in zip(weights, updates))
        W += aggregate
        record = {
            "round": rnd + 1,
            "active_clients": len(updates),
            "active_client_ids": ",".join(map(str, participating_client_ids)),
        }
        train_probabilities = predict_federated(W, X)
        train_metrics = evaluate_model(y, train_probabilities, "Training")
        record["training_cross_entropy"] = cross_entropy_loss(y, train_probabilities)
        for key in ("Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OVR"):
            record[f"training_{key.lower()}"] = train_metrics[key]
        if X_val is not None and y_val is not None:
            val_probabilities = predict_federated(W, X_val)
            val_metrics = evaluate_model(y_val, val_probabilities, "Validation")
            record["validation_cross_entropy"] = cross_entropy_loss(y_val, val_probabilities)
            for key in ("Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OVR"):
                record[f"validation_{key.lower()}"] = val_metrics[key]
        history.append(record)
    return W, pd.DataFrame(history), communication_bytes


def predict_federated(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    return softmax(add_bias(X) @ W)

"""FedAvg entry point backed by the shared federated trainer."""

from .federated import fed_train


def train_fedavg(X, y, clients, **kwargs):
    return fed_train(X, y, clients, method="fedavg", **kwargs)

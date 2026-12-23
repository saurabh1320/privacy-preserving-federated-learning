"""FedProx entry point backed by the shared federated trainer."""

from .federated import fed_train


def train_fedprox(X, y, clients, **kwargs):
    return fed_train(X, y, clients, method="fedprox", **kwargs)

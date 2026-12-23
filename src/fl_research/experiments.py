"""Experiment orchestration without UI or network-communication behavior."""

import pandas as pd

from .config import DEFAULT_CONFIG, ExperimentConfig
from .evaluation import evaluate_model
from .models.centralized import fit_centralized_models
from .models.federated import fed_train, predict_federated
from .data.preprocessing import audit_split_indices
from .partitioning import audit_client_partitions, describe_clients, make_dirichlet_clients, make_iid_clients


def run_centralized_experiments(X_train, y_train, X_test, y_test, *, seed: int = 42):
    models = fit_centralized_models(X_train, y_train, seed)
    metrics = [evaluate_model(y_test, model.predict_proba(X_test), name)
               for name, model in models.items()]
    return models, pd.DataFrame(metrics)


def run_federated_experiments(
    X_train, y_train, X_val, y_val, X_test, y_test,
    config: ExperimentConfig = DEFAULT_CONFIG,
    *, split_indices=None, modeling_rows=None,
):
    partitions = {
        "IID": make_iid_clients(y_train, config.n_clients, config.seed),
        "Non-IID": make_dirichlet_clients(
            y_train, config.n_clients, config.dirichlet_alpha, config.seed
        ),
    }
    client_audits = {
        name: audit_client_partitions(clients, len(y_train))
        for name, clients in partitions.items()
    }
    client_distributions = {
        name: describe_clients(clients, y_train)
        for name, clients in partitions.items()
    }
    split_audit = None
    if split_indices is not None and modeling_rows is not None:
        split_audit = audit_split_indices(
            split_indices["train"], split_indices["validation"], split_indices["test"], modeling_rows
        )
        if len(split_indices["train"]) != len(y_train):
            raise ValueError("Saved training indices must match the training labels passed to the clients.")
        if len(split_indices["validation"]) != len(y_val) or len(split_indices["test"]) != len(y_test):
            raise ValueError("Saved validation/test indices must match their corresponding split arrays.")
    records, models, histories, communication = [], {}, {}, {}
    for distribution, clients in partitions.items():
        for method in ("fedavg", "fedprox"):
            method_label = "FedAvg" if method == "fedavg" else "FedProx"
            name = f"{method_label} {distribution}"
            W, history, byte_count = fed_train(
                X_train, y_train, clients,
                method=method,
                rounds=config.rounds,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate,
                mu=config.fedprox_mu,
                dropout_rate=config.dropout_rate,
                compression=config.compression,
                min_active_clients=config.min_active_clients,
                seed=config.seed,
                X_val=X_val,
                y_val=y_val,
            )
            models[name] = W
            histories[name] = history
            communication[name] = byte_count
            records.append(evaluate_model(y_test, predict_federated(W, X_test), name))
    return {
        "results": pd.DataFrame(records),
        "models": models,
        "histories": histories,
        "communication_bytes": communication,
        "partitions": partitions,
        "client_distributions": client_distributions,
        "client_partition_audits": client_audits,
        "split_indices": split_indices,
        "split_audit": split_audit,
        "split_seeds": {
            "train_test_split": config.seed,
            "train_validation_split": config.seed + 1,
            "client_partition": config.seed,
            "federated_sampling": config.seed,
        },
        "config": config,
        "method": "FedAvg and FedProx",
        "distribution": "IID and Non-IID",
        "experiment_design": [
            {"method": method, "distribution": distribution}
            for distribution in partitions for method in ("fedavg", "fedprox")
        ],
        "result_origin": "new_run",
    }


def run_single_federated_experiment(
    X_train, y_train, X_val, y_val, X_test, y_test,
    *, method: str, distribution: str, config: ExperimentConfig = DEFAULT_CONFIG,
    class_names=None, split_indices=None, modeling_rows=None,
):
    """Run one UI-selected algorithm/partition pair with notebook settings."""
    method = method.lower()
    if method not in {"fedavg", "fedprox"}:
        raise ValueError("method must be 'fedavg' or 'fedprox'")
    if distribution not in {"IID", "Non-IID"}:
        raise ValueError("distribution must be 'IID' or 'Non-IID'")
    if config.n_clients < 2:
        raise ValueError("At least two clients are required by the current dropout quorum.")
    if config.rounds < 1 or config.local_epochs < 1:
        raise ValueError("Rounds and local epochs must be positive integers.")
    if config.dirichlet_alpha <= 0:
        raise ValueError("Dirichlet alpha must be greater than zero.")
    if config.fedprox_mu < 0 or config.learning_rate <= 0:
        raise ValueError("FedProx mu must be non-negative and learning rate must be positive.")

    if distribution == "IID":
        clients = make_iid_clients(y_train, config.n_clients, config.seed)
    else:
        clients = make_dirichlet_clients(
            y_train, config.n_clients, config.dirichlet_alpha, config.seed
        )
    partition_audit = audit_client_partitions(clients, len(y_train))
    split_audit = None
    if split_indices is not None and modeling_rows is not None:
        split_audit = audit_split_indices(
            split_indices["train"], split_indices["validation"], split_indices["test"], modeling_rows
        )
        if len(split_indices["train"]) != len(y_train):
            raise ValueError("Saved training indices must match the training labels passed to the clients.")
        if len(split_indices["validation"]) != len(y_val) or len(split_indices["test"]) != len(y_test):
            raise ValueError("Saved validation/test indices must match their corresponding split arrays.")
    name = f"{'FedAvg' if method == 'fedavg' else 'FedProx'} {distribution}"
    W, history, byte_count = fed_train(
        X_train, y_train, clients,
        method=method,
        rounds=config.rounds,
        local_epochs=config.local_epochs,
        learning_rate=config.learning_rate,
        mu=config.fedprox_mu,
        dropout_rate=config.dropout_rate,
        compression=config.compression,
        min_active_clients=min(config.min_active_clients, config.n_clients),
        seed=config.seed,
        X_val=X_val,
        y_val=y_val,
    )
    probabilities = predict_federated(W, X_test)
    metrics = evaluate_model(y_test, probabilities, name)
    from sklearn.metrics import confusion_matrix
    result = {
        "results": pd.DataFrame([metrics]),
        "models": {name: W},
        "histories": {name: history},
        "communication_bytes": {name: byte_count},
        "partitions": {distribution: clients},
        "client_distributions": {distribution: describe_clients(clients, y_train)},
        "partition_audit": partition_audit,
        "split_indices": split_indices,
        "split_audit": split_audit,
        "split_seeds": {
            "train_test_split": config.seed,
            "train_validation_split": config.seed + 1,
            "client_partition": config.seed,
            "federated_sampling": config.seed,
        },
        "config": config,
        "result_origin": "new_run",
        "model_name": name,
        "method": method,
        "distribution": distribution,
        "experiment_design": [{"method": method, "distribution": distribution}],
        "round_metric_semantics": (
            "Training/validation metrics are computed on the aggregated global model after each round; "
            "they are diagnostics and do not affect client updates or model selection."
        ),
        "feature_names": [],
        "probabilities": probabilities,
        "y_test": y_test,
        "confusion_matrix": confusion_matrix(y_test, probabilities.argmax(axis=1)),
        "class_names": list(class_names) if class_names is not None else [],
    }
    return result

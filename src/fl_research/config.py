"""Configuration values for notebook-compatible experiment runs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    n_clients: int = 3
    rounds: int = 35
    local_epochs: int = 2
    dirichlet_alpha: float = 0.3
    fedprox_mu: float = 0.06
    learning_rate: float = 0.05
    seed: int = 42
    dropout_rate: float = 0.0
    compression: bool = False
    min_active_clients: int = 2
    chunk_size: int = 500_000


DEFAULT_CONFIG = ExperimentConfig()

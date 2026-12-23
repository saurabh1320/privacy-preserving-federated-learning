"""Centralized baseline estimators from the research notebook."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def make_logistic_regression(seed: int = 42) -> LogisticRegression:
    return LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed)


def make_random_forest(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )


def fit_centralized_models(X_train, y_train, seed: int = 42) -> dict[str, object]:
    models = {
        "Centralized Logistic Regression": make_logistic_regression(seed),
        "Centralized Random Forest": make_random_forest(seed),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models

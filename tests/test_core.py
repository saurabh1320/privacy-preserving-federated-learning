import json
import hashlib

import numpy as np
import pandas as pd
import pytest

from fl_research.data.features import assessment_features, registration_features
from fl_research.data.preprocessing import audit_split_indices, prepare_data
from fl_research.evaluation import evaluate_model
from fl_research.experiment_manager import load_recorded_metrics
from fl_research.experiment_manager import fingerprint_files, load_run_history, save_experiment, save_centralized_experiment
from fl_research.config import ExperimentConfig
from fl_research.experiments import run_single_federated_experiment
from fl_research.reporting import build_pdf_report
from fl_research.models.fedavg import train_fedavg
from fl_research.models.fedprox import train_fedprox
from fl_research.partitioning import audit_client_partitions, make_dirichlet_clients, make_iid_clients


def test_registration_and_assessment_aggregates():
    reg = pd.DataFrame({
        "code_module": ["A", "A"], "code_presentation": ["P", "P"],
        "id_student": [1, 2], "date_registration": ["-2", "0"],
        "date_unregistration": ["?", "10"],
    })
    got = registration_features(reg)
    assert got["was_unregistered"].tolist() == [0, 1]
    scores = pd.DataFrame({"id_assessment": [1, 1], "id_student": [1, 1],
                           "date_submitted": [5, 8], "score": [80, 90]})
    assessments = pd.DataFrame({"id_assessment": [1], "code_module": ["A"],
                                "code_presentation": ["P"], "date": [4]})
    result = assessment_features(scores, assessments).iloc[0]
    assert result.assessment_mean == 85
    assert result.mean_submission_delay == 2.5


def test_partitions_cover_each_index_once_and_seed_repeats():
    y = np.repeat(np.arange(3), 20)
    for make in (make_iid_clients, make_dirichlet_clients):
        clients = make(y, n_clients=3, seed=42)
        all_indices = np.concatenate(clients)
        assert sorted(all_indices.tolist()) == list(range(len(y)))
        repeated = make(y, n_clients=3, seed=42)
        assert all(np.array_equal(a, b) for a, b in zip(clients, repeated))
        assert audit_client_partitions(clients, len(y))["all_training_rows_assigned_once"]


def test_client_partition_audit_rejects_overlap_and_missing_rows():
    with pytest.raises(ValueError, match="overlap"):
        audit_client_partitions([np.array([0, 1]), np.array([1, 2])], 3)
    with pytest.raises(ValueError, match="exactly once"):
        audit_client_partitions([np.array([0]), np.array([1])], 3)


def test_prepare_data_group_split_and_shapes():
    n = 60
    frame = pd.DataFrame({
        "id_student": np.repeat(np.arange(n // 2), 2), "final_result": np.tile(["Pass", "Fail"], n // 2),
        "numeric": np.arange(n, dtype=float), "category": np.tile(["x", "y"], n // 2),
    })
    frame.loc[0, "numeric"] = np.nan
    prepared = prepare_data(frame)
    assert prepared.X_train.dtype == np.float32
    assert prepared.X_train.shape[1] == prepared.X_val.shape[1] == prepared.X_test.shape[1]
    assert set(prepared.train_indices).isdisjoint(prepared.validation_indices)
    assert set(prepared.train_indices).isdisjoint(prepared.test_indices)
    assert set(prepared.validation_indices).isdisjoint(prepared.test_indices)
    assert prepared.split_audit["pairwise_disjoint"]
    assert prepared.split_audit["all_rows_assigned_once"]
    group_by_split = [
        set(frame.iloc[index]["id_student"])
        for index in (prepared.train_indices, prepared.validation_indices, prepared.test_indices)
    ]
    assert group_by_split[0].isdisjoint(group_by_split[1])
    assert group_by_split[0].isdisjoint(group_by_split[2])
    assert group_by_split[1].isdisjoint(group_by_split[2])


def test_split_audit_rejects_train_test_overlap_and_missing_rows():
    with pytest.raises(ValueError, match="train and test.*overlap"):
        audit_split_indices([0, 1], [2], [1, 3], 4)
    with pytest.raises(ValueError, match="cover each modeling row"):
        audit_split_indices([0], [1], [2], 4)


def test_fedavg_fedprox_and_metrics_smoke():
    X = np.asarray([[-1.0], [-0.5], [0.5], [1.0]], dtype=np.float32)
    y = np.asarray([0, 0, 1, 1])
    clients = [np.asarray([0, 2]), np.asarray([1, 3])]
    kwargs = {"rounds": 2, "local_epochs": 2, "seed": 42, "X_val": X, "y_val": y}
    W_avg, hist_avg, bytes_avg = train_fedavg(X, y, clients, **kwargs)
    W_prox, hist_prox, bytes_prox = train_fedprox(X, y, clients, mu=0.06, **kwargs)
    assert W_avg.shape == W_prox.shape == (2, 2)
    assert len(hist_avg) == len(hist_prox) == 2
    assert {"training_cross_entropy", "validation_cross_entropy", "training_macro_f1",
            "validation_macro_f1", "active_client_ids"}.issubset(hist_avg.columns)
    assert hist_avg["active_client_ids"].tolist() == ["1,2", "1,2"]
    assert bytes_avg > 0 and bytes_prox > 0
    scores = evaluate_model(y, np.asarray([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]))
    assert scores["Accuracy"] == 1.0
    assert scores["Macro_F1"] == 1.0


def test_recorded_metrics_are_labeled_as_recorded(tmp_path):
    path = tmp_path / "metrics.csv"
    pd.DataFrame([{"Model": "previous run", "Accuracy": 0.5}]).to_csv(path, index=False)
    loaded = load_recorded_metrics(path)
    assert loaded["result_origin"] == "recorded_artifact"
    assert loaded["results"].iloc[0]["Accuracy"] == 0.5


def test_dataset_fingerprints_include_name_size_and_sha256(tmp_path):
    file = tmp_path / "dataset.csv"
    file.write_bytes(b"a,b\n1,2\n")
    record = fingerprint_files([file], base_dir=tmp_path)[0]
    assert record["name"] == "dataset.csv"
    assert record["size_bytes"] == file.stat().st_size
    assert record["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()


def test_pdf_report_export_is_valid_pdf_header():
    result = build_pdf_report("Research summary", ["Source: recorded notebook output."])
    assert result.startswith(b"%PDF-1.4")
    assert result.endswith(b"%%EOF")


def test_single_federated_run_is_saved_with_provenance(tmp_path):
    X_train = np.asarray([[-1.0], [-0.5], [0.5], [1.0]], dtype=np.float32)
    y_train = np.asarray([0, 0, 1, 1])
    X_val = np.asarray([[-0.25], [0.25]], dtype=np.float32)
    y_val = np.asarray([0, 1])
    X_test = np.asarray([[-0.75], [0.75]], dtype=np.float32)
    y_test = np.asarray([0, 1])
    splits = {"train": np.arange(4), "validation": np.arange(4, 6), "test": np.arange(6, 8)}
    config = ExperimentConfig(n_clients=2, rounds=2, local_epochs=1, seed=7)
    result = run_single_federated_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        method="fedavg", distribution="IID", config=config,
        class_names=["Fail", "Pass"],
        split_indices=splits, modeling_rows=8,
    )
    source = tmp_path / "oulad-source.csv"
    source.write_bytes(b"row,data\n1,example\n")
    result["provenance"] = {
        "modeling_rows": 8,
        "source_files": fingerprint_files([source], base_dir=tmp_path),
    }
    result["feature_names"] = ["feature"]
    result["preprocessing_metadata"] = {"scaler": "StandardScaler"}
    assert result["result_origin"] == "new_run"
    assert len(result["histories"]["FedAvg IID"]) == 2
    assert result["partition_audit"]["all_training_rows_assigned_once"]
    folder = save_experiment(result, tmp_path, "smoke-run")
    history = load_run_history(tmp_path)
    assert folder.joinpath("confusion_matrix.csv").is_file()
    assert folder.joinpath("class_metrics.csv").is_file()
    assert folder.joinpath("predictions.csv").is_file()
    assert folder.joinpath("client_indices.npz").is_file()
    assert folder.joinpath("client_distributions", "IID.csv").is_file()
    assert folder.joinpath("split_indices.npz").is_file()
    saved_splits = np.load(folder / "split_indices.npz")
    assert np.array_equal(saved_splits["train"], splits["train"])
    assert np.array_equal(saved_splits["test"], splits["test"])
    assert json.loads((folder / "manifest.json").read_text())["split_audit"]["pairwise_disjoint"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["algorithm"] == "fedavg"
    assert manifest["config"]["seed"] == 7
    assert manifest["runtime_versions"]["python"]
    assert manifest["provenance"]["source_files"][0]["sha256"]
    assert history.iloc[0]["Result_Origin"] == "new_run"


def test_centralized_experiment_persists_model_and_same_split_audit(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from fl_research.evaluation import evaluate_model

    X = np.asarray([[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0], [-1.5], [1.5]], dtype=np.float32)
    y = np.asarray([0, 0, 0, 1, 1, 1, 0, 1])
    model = LogisticRegression(random_state=42).fit(X[:6], y[:6])
    source = tmp_path / "oulad.csv"
    source.write_bytes(b"x,y\n1,0\n")
    probs_test = model.predict_proba(X[6:])
    probs_val = model.predict_proba(X[2:4])
    split = {"train": np.asarray([0, 1, 4, 5]), "validation": np.asarray([2, 3]), "test": np.arange(6, 8)}
    result = {
        "model": model, "model_name": "Centralized Logistic Regression",
        "metrics": evaluate_model(y[6:], probs_test, "Centralized Logistic Regression"),
        "validation_metrics": evaluate_model(y[2:4], probs_val, "Centralized Logistic Regression"),
        "probabilities": probs_test, "y_test": y[6:], "class_names": ["Fail", "Pass"],
        "feature_names": ["x"], "split_indices": split,
        "provenance": {"modeling_rows": 8, "source_files": fingerprint_files([source], base_dir=tmp_path)},
        "split_seeds": {"train_test_split": 42}, "preprocessing_metadata": {"scaler": "StandardScaler"},
        "config": {"random_seed": 42},
    }
    folder = save_centralized_experiment(result, tmp_path, "central-smoke")
    assert folder.joinpath("model.joblib").is_file()
    assert folder.joinpath("class_metrics.csv").is_file()
    assert folder.joinpath("predictions.csv").is_file()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["experiment_type"] == "centralized"
    assert manifest["split_audit"]["all_rows_assigned_once"]
    assert manifest["client_federation"] is None

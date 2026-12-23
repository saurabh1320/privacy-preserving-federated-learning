"""Audit the saved six-run cohort without reloading data or retraining."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fl_research.evaluation import evaluate_model


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiment_runs"
COHORT = ROOT / "research_comparison" / "overall_comparison.csv"


def verify():
    comparison = pd.read_csv(COHORT)
    assert len(comparison) == 6, f"Expected six controlled runs, found {len(comparison)}"
    baseline_id = "20261209-131008-b8607e"
    baseline = json.loads((RUNS / baseline_id / "manifest.json").read_text(encoding="utf-8"))
    source_hashes = {item["name"]: item["sha256"] for item in baseline["provenance"]["source_files"]}
    with np.load(RUNS / baseline_id / "split_indices.npz") as stored:
        reference_splits = {key: stored[key].copy() for key in ("train", "validation", "test")}
    report = []
    for _, row in comparison.iterrows():
        folder = RUNS / str(row["Run_ID"])
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "completed"
        assert {item["name"]: item["sha256"] for item in manifest["provenance"]["source_files"]} == source_hashes
        with np.load(folder / "split_indices.npz") as archive:
            for key, expected in reference_splits.items():
                assert np.array_equal(archive[key], expected), f"{folder.name}: {key} indices differ"
        with np.load(folder / "evaluation.npz") as evaluation:
            y_true = evaluation["y_test"]
            probabilities = evaluation["probabilities"]
        metrics = evaluate_model(y_true, probabilities, str(row["Model"]))
        for key in ("Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OVR"):
            assert np.isclose(float(row[key]), float(metrics[key]), atol=1e-12, equal_nan=True), f"{folder.name}: metric mismatch {key}"
        assert (folder / "confusion_matrix.csv").is_file()
        prediction_file = (ROOT / "research_comparison" / "experiment1_predictions_derived.csv"
                           if folder.name == baseline_id else folder / "predictions.csv")
        assert prediction_file.is_file()
        if manifest.get("experiment_type") == "centralized":
            assert (folder / "model.joblib").is_file()
            assert (folder / "validation_metrics.csv").is_file()
        else:
            cfg = manifest["config"]
            assert cfg["n_clients"] == 3 and cfg["rounds"] == 35 and cfg["local_epochs"] == 2
            assert cfg["seed"] == 42 and cfg["learning_rate"] == 0.05
            assert manifest["split_audit"]["pairwise_disjoint"]
            assert manifest["client_partition_audits"][manifest["data_distribution"]]["all_training_rows_assigned_once"]
            history_files = list((folder / "histories").glob("*.csv"))
            assert len(history_files) == 1
            history = pd.read_csv(history_files[0])
            assert len(history) == 35
            assert {"training_cross_entropy", "validation_cross_entropy", "active_client_ids"}.issubset(history.columns)
            assert (history["active_clients"] == 3).all()
            assert history["active_client_ids"].eq("1,2,3").all()
            assert (folder / "client_indices.npz").is_file()
            assert (folder / "client_distributions" / f"{manifest['data_distribution']}.csv").is_file()
        report.append(f"PASS {row['Model']} [{folder.name}]")
    return report


if __name__ == "__main__":
    for line in verify():
        print(line)
    print("PASS six-run cohort, saved metrics, shared split, OULAD hashes, and required artifacts")

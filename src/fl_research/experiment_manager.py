"""Persist experiment outputs with explicit provenance and completion status."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import joblib

import numpy as np
import pandas as pd
import sklearn

from .data.preprocessing import audit_split_indices
from .partitioning import audit_client_partitions
from .evaluation import classification_outputs


def fingerprint_files(paths, *, base_dir: str | Path) -> list[dict]:
    """Return SHA-256 and size for each dataset file, streaming large inputs."""
    base = Path(base_dir).resolve()
    fingerprints = []
    for item in paths:
        path = Path(item).resolve()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        fingerprints.append({
            "name": path.relative_to(base).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })
    return fingerprints


def save_experiment(result: dict, output_dir: str | Path, run_id: str) -> Path:
    """Save completed new-run metrics, histories, weights, config, and metadata."""
    split_indices = result.get("split_indices")
    provenance = result.get("provenance", {})
    if not split_indices or result.get("split_audit") is None:
        raise ValueError("A saved run requires verified train/validation/test row indices.")
    if "modeling_rows" not in provenance:
        raise ValueError("Run provenance must include modeling_rows to validate split indices.")
    source_files = provenance.get("source_files", [])
    if not source_files or any(
        len(file.get("sha256", "")) != 64
        or any(character not in "0123456789abcdef" for character in file["sha256"].lower())
        for file in source_files
    ):
        raise ValueError("Each input dataset file must have a recorded SHA-256 fingerprint.")
    if not result.get("feature_names") or not result.get("preprocessing_metadata"):
        raise ValueError("Feature order and fitted preprocessing metadata are required for reproducibility.")
    if not result.get("split_seeds"):
        raise ValueError("Split, partition, and training random seeds must be recorded.")
    if "y_test" not in result or "probabilities" not in result:
        raise ValueError("Test labels and model probabilities are required to audit saved metrics.")
    split_audit = audit_split_indices(
        split_indices["train"], split_indices["validation"], split_indices["test"],
        int(provenance["modeling_rows"]),
    )
    partition_training_rows = result.get("partition_audit", {}).get(
        "training_rows", split_audit["train_rows"]
    )
    if int(partition_training_rows) != split_audit["train_rows"]:
        raise ValueError("Client training partition size does not match the saved training split.")
    if len(result["y_test"]) != split_audit["test_rows"]:
        raise ValueError("Saved test labels do not match the test split indices.")
    probabilities = np.asarray(result["probabilities"])
    if probabilities.ndim != 2 or probabilities.shape[0] != split_audit["test_rows"]:
        raise ValueError("Saved prediction probabilities do not match the test split.")
    client_audits = {
        distribution: audit_client_partitions(clients, split_audit["train_rows"])
        for distribution, clients in result.get("partitions", {}).items()
    }
    root = Path(output_dir) / run_id
    root.mkdir(parents=True, exist_ok=False)
    config = result["config"]
    manifest = {
        "run_id": run_id,
        "status": "completed",
        "result_origin": result.get("result_origin", "new_run"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "algorithm": result.get("method"),
        "data_distribution": result.get("distribution"),
        "experiment_design": result.get("experiment_design", []),
        "round_metric_semantics": result.get("round_metric_semantics", ""),
        "class_names": result.get("class_names", []),
        "provenance": provenance,
        "partition_audit": result.get("partition_audit", {}),
        "client_partition_audits": client_audits,
        "split_audit": split_audit,
        "split_seeds": result.get("split_seeds", {}),
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "features": result.get("feature_names", []),
        "preprocessing": result.get("preprocessing_metadata", {}),
        "communication_bytes": result["communication_bytes"],
        "artifacts": {"metrics": "metrics.csv", "histories": "histories/",
                      "models": "models.npz", "confusion_matrix": "confusion_matrix.csv",
                      "client_indices": "client_indices.npz",
                      "client_distributions": "client_distributions/",
                      "split_indices": "split_indices.npz",
                      "evaluation": "evaluation.npz",
                      "preprocessing": "preprocessing.json"},
    }
    result["results"].to_csv(root / "metrics.csv", index=False)
    class_output = classification_outputs(result["y_test"], probabilities, result.get("class_names"))
    class_rows = []
    for label in result.get("class_names", []):
        item = class_output["report"].get(label, {})
        class_rows.append({"Class": label, "Precision": item.get("precision"),
                           "Recall": item.get("recall"), "F1": item.get("f1-score"),
                           "Support": item.get("support")})
    pd.DataFrame(class_rows).to_csv(root / "class_metrics.csv", index=False)
    validation_metrics = result.get("validation_metrics")
    if validation_metrics:
        pd.DataFrame([validation_metrics]).to_csv(root / "validation_metrics.csv", index=False)
    predicted = np.argmax(probabilities, axis=1)
    prediction_data = {"y_true": np.asarray(result["y_test"]), "y_pred": predicted}
    prediction_data.update({f"probability_{name}": probabilities[:, i]
                            for i, name in enumerate(result.get("class_names", []))})
    pd.DataFrame(prediction_data).to_csv(root / "predictions.csv", index=False)
    histories = root / "histories"
    histories.mkdir()
    for name, history in result["histories"].items():
        history.to_csv(histories / f"{_safe_name(name)}.csv", index=False)
    np.savez(root / "models.npz", **{
        _safe_name(name): weights for name, weights in result["models"].items()
    })
    if result.get("partitions"):
        np.savez_compressed(root / "client_indices.npz", **{
            f"{_safe_name(distribution)}_client_{index + 1}": client_indices
            for distribution, clients in result["partitions"].items()
            for index, client_indices in enumerate(clients)
        })
        distributions = root / "client_distributions"
        distributions.mkdir()
        for distribution, table in result.get("client_distributions", {}).items():
            table.to_csv(distributions / f"{_safe_name(distribution)}.csv", index=False)
    np.savez_compressed(root / "split_indices.npz", **{
        key: np.asarray(split_indices[key], dtype=np.int64)
        for key in ("train", "validation", "test")
    })
    if "y_test" in result and "probabilities" in result:
        np.savez_compressed(
            root / "evaluation.npz",
            y_test=np.asarray(result["y_test"], dtype=np.int64),
            probabilities=np.asarray(result["probabilities"], dtype=np.float64),
        )
    (root / "preprocessing.json").write_text(
        json.dumps(result.get("preprocessing_metadata", {}), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if "confusion_matrix" in result:
        np.savetxt(root / "confusion_matrix.csv", result["confusion_matrix"],
                   delimiter=",", fmt="%d")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def save_centralized_experiment(result: dict, output_dir: str | Path, run_id: str) -> Path:
    """Persist one centralized baseline with the same split/provenance audit as FL runs."""
    from sklearn.metrics import confusion_matrix

    split_indices = result["split_indices"]
    provenance = result["provenance"]
    split_audit = audit_split_indices(
        split_indices["train"], split_indices["validation"], split_indices["test"],
        int(provenance["modeling_rows"]),
    )
    if len(result["y_test"]) != split_audit["test_rows"]:
        raise ValueError("Centralized test predictions do not match the saved test split.")
    root = Path(output_dir) / run_id
    root.mkdir(parents=True, exist_ok=False)
    model = result["model"]
    probabilities = np.asarray(result["probabilities"])
    metrics = result["metrics"]
    predictions = probabilities.argmax(axis=1)
    cm = confusion_matrix(result["y_test"], predictions, labels=np.arange(len(result["class_names"])))
    outputs = classification_outputs(result["y_test"], probabilities, result["class_names"])
    report = outputs["report"]
    pd.DataFrame([metrics]).to_csv(root / "metrics.csv", index=False)
    pd.DataFrame([result["validation_metrics"]]).to_csv(root / "validation_metrics.csv", index=False)
    pd.DataFrame([{"Class": name, "Precision": report[name]["precision"],
                   "Recall": report[name]["recall"], "F1": report[name]["f1-score"],
                   "Support": report[name]["support"]}
                  for name in result["class_names"]]).to_csv(root / "class_metrics.csv", index=False)
    np.savetxt(root / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    prediction_data = {"y_true": result["y_test"], "y_pred": predictions}
    prediction_data.update({f"probability_{name}": probabilities[:, i]
                            for i, name in enumerate(result["class_names"])})
    pd.DataFrame(prediction_data).to_csv(root / "predictions.csv", index=False)
    np.savez_compressed(root / "evaluation.npz", y_test=result["y_test"], probabilities=probabilities)
    np.savez_compressed(root / "split_indices.npz", **{
        key: np.asarray(split_indices[key], dtype=np.int64)
        for key in ("train", "validation", "test")
    })
    joblib.dump(model, root / "model.joblib")
    (root / "preprocessing.json").write_text(
        json.dumps(result["preprocessing_metadata"], indent=2, allow_nan=False), encoding="utf-8"
    )
    manifest = {
        "run_id": run_id, "status": "completed", "result_origin": "new_run",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_type": "centralized", "algorithm": result["model_name"],
        "config": result["config"], "model_parameters": model.get_params(),
        "class_names": result["class_names"], "features": result["feature_names"],
        "provenance": provenance, "split_audit": split_audit,
        "split_seeds": result["split_seeds"], "preprocessing": result["preprocessing_metadata"],
        "client_federation": None,
        "runtime_versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "communication_bytes": {},
        "artifacts": {"metrics": "metrics.csv", "validation_metrics": "validation_metrics.csv",
                      "class_metrics": "class_metrics.csv", "confusion_matrix": "confusion_matrix.csv",
                      "predictions": "predictions.csv", "evaluation": "evaluation.npz",
                      "model": "model.joblib", "split_indices": "split_indices.npz",
                      "preprocessing": "preprocessing.json"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return root


def load_recorded_metrics(path: str | Path):
    """Load an existing exported metrics table and label it as recorded data."""
    return {"results": pd.read_csv(path), "result_origin": "recorded_artifact", "source": str(path)}


def load_run_history(output_dir: str | Path):
    """Read metrics from completed run folders; malformed folders are skipped."""
    root = Path(output_dir)
    records = []
    if not root.exists():
        return pd.DataFrame()
    for manifest_path in sorted(root.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "completed":
                continue
            metrics = pd.read_csv(manifest_path.parent / "metrics.csv")
            metrics["Run_ID"] = manifest["run_id"]
            metrics["Result_Origin"] = manifest.get("result_origin", "new_run")
            metrics["Created_At_UTC"] = manifest.get("created_at_utc", "")
            config = manifest.get("config", {})
            for key in ("n_clients", "rounds", "local_epochs", "dirichlet_alpha",
                        "fedprox_mu", "learning_rate", "seed", "dropout_rate", "compression"):
                metrics[key] = config.get(key)
            bytes_by_model = manifest.get("communication_bytes", {})
            metrics["Update_Bytes"] = metrics["Model"].map(bytes_by_model)
            records.append(metrics)
        except (OSError, ValueError, KeyError):
            continue
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)

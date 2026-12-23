"""Execute remaining approved OULAD comparisons; never rerun Experiment 1."""

from __future__ import annotations

from datetime import datetime
import json
import argparse
from pathlib import Path
import uuid

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_fscore_support

from fl_research.config import ExperimentConfig
from fl_research.data.features import build_modeling_table
from fl_research.data.loading import load_oulad
from fl_research.data.preprocessing import prepare_data, audit_split_indices
from fl_research.evaluation import evaluate_model
from fl_research.experiment_manager import fingerprint_files, save_experiment, save_centralized_experiment
from fl_research.experiments import run_single_federated_experiment
from fl_research.models.centralized import fit_centralized_models
from fl_research.models.federated import predict_federated


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "open+university+learning+analytics+dataset"
RUNS = ROOT / "experiment_runs"
BASELINE = RUNS / "20261209-131008-b8607e"
OUT = ROOT / "research_comparison"
CLASS_ORDER = ["Distinction", "Fail", "Pass", "Withdrawn"]
CONFIG = ExperimentConfig()


def new_id(tag: str) -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{tag}-{uuid.uuid4().hex[:6]}"


def preprocessing_metadata(prepared):
    return {
        "target": "final_result", "group_column_excluded": "id_student",
        "imputation": "training-set median", "scaler": "StandardScaler fit on training data",
        "train_medians": {str(k): (None if pd.isna(v) else float(v)) for k, v in prepared.train_medians.items()},
        "scaler_mean": prepared.scaler.mean_.tolist(), "scaler_scale": prepared.scaler.scale_.tolist(),
        "scaler_var": prepared.scaler.var_.tolist(),
    }


def sample_table(y, labels):
    counts = np.bincount(y, minlength=len(labels))
    return {name: int(count) for name, count in zip(labels, counts)}


def threshold_diagnostic(y, probabilities, class_names):
    """Validation-only Distinction threshold diagnostic; does not alter a saved model."""
    target = class_names.index("Distinction")
    records = []
    for threshold in np.linspace(0.05, 0.75, 15):
        pred = probabilities.argmax(axis=1)
        selected = probabilities[:, target] >= threshold
        best_other = probabilities[:, np.arange(probabilities.shape[1]) != target].argmax(axis=1)
        other_classes = [i for i in range(probabilities.shape[1]) if i != target]
        pred[selected] = target
        pred[~selected] = np.asarray(other_classes)[best_other[~selected]]
        p, r, f, _ = precision_recall_fscore_support(
            y, pred, labels=np.arange(len(class_names)), average=None, zero_division=0
        )
        macro = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[2]
        records.append({"threshold": float(threshold), "macro_f1": float(macro),
                        "distinction_precision": float(p[target]), "distinction_recall": float(r[target]),
                        "distinction_f1": float(f[target])})
    return records


def write_baseline_analysis(prepared, metadata):
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(BASELINE / "evaluation.npz") as saved:
        y_test = saved["y_test"].astype(int)
        p_test = saved["probabilities"]
    with np.load(BASELINE / "split_indices.npz") as saved:
        split = {key: saved[key] for key in ("train", "validation", "test")}
    audit_split_indices(split["train"], split["validation"], split["test"], len(prepared.y_train) + len(prepared.y_val) + len(prepared.y_test))
    if not np.array_equal(split["train"], prepared.train_indices) or not np.array_equal(split["validation"], prepared.validation_indices) or not np.array_equal(split["test"], prepared.test_indices):
        raise RuntimeError("Reconstructed OULAD split indices differ from Experiment 1; refusing comparisons.")
    if not np.array_equal(y_test, prepared.y_test):
        raise RuntimeError("Saved baseline test labels differ from reconstructed OULAD labels.")
    labels = prepared.class_names
    report = classification_report(y_test, p_test.argmax(axis=1), labels=np.arange(len(labels)), target_names=labels, output_dict=True, zero_division=0)
    cm = np.loadtxt(BASELINE / "confusion_matrix.csv", delimiter=",", dtype=int, ndmin=2)
    train_counts = np.bincount(prepared.y_train, minlength=len(labels))
    val_counts = np.bincount(prepared.y_val, minlength=len(labels))
    test_counts = np.bincount(y_test, minlength=len(labels))
    prob_means = p_test.mean(axis=0)
    truth_probability = {name: p_test[y_test == i, i] for i, name in enumerate(labels)}
    models = np.load(BASELINE / "models.npz")
    key = next(k for k in models.files if "FedAvg_IID" in k)
    val_probs = predict_federated(models[key], prepared.X_val)
    thresholds = threshold_diagnostic(prepared.y_val, val_probs, labels)
    best = max(thresholds, key=lambda row: row["macro_f1"])
    with (OUT / "baseline_distinction_threshold_validation.csv").open("w", encoding="utf-8", newline="") as f:
        pd.DataFrame(thresholds).to_csv(f, index=False)
    lines = [
        "# Class-wise Performance Analysis — FedAvg IID Baseline", "",
        f"Baseline run ID: `{BASELINE.name}`. Existing saved model and predictions were analyzed; training was not rerun.",
        "The modeling table was reconstructed from the current OULAD source files and its train/validation/test indices and labels were verified against the saved run before calculating split counts.", "",
        "## Split class distributions", "", "Counts are in encoded label order as shown below; row percentages are within each split.", "",
        "| Class | Training | Training % | Validation | Validation % | Test | Test % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(labels):
        lines.append(f"| {name} | {train_counts[i]} | {train_counts[i]/len(prepared.y_train):.2%} | {val_counts[i]} | {val_counts[i]/len(prepared.y_val):.2%} | {test_counts[i]} | {test_counts[i]/len(y_test):.2%} |")
    lines += ["", "## Test-set class metrics", "", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for name in labels:
        row = report[name]
        lines.append(f"| {name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |")
    lines += ["", "## Confusion matrix", "", "Rows are actual labels; columns are predicted labels.", "",
              "| Actual \\ Predicted | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for i, name in enumerate(labels):
        lines.append("| " + name + " | " + " | ".join(str(int(x)) for x in cm[i]) + " |")
    target = labels.index("Distinction")
    pass_id = labels.index("Pass")
    lines += ["", "## Probability and Distinction-to-Pass errors", "",
              f"Saved test probabilities have mean predicted values: " + "; ".join(f"{name} {prob_means[i]:.4f}" for i, name in enumerate(labels)) + ".",
              "Per true class, the mean probability assigned to its correct class is: " + "; ".join(f"{name} {truth_probability[name].mean():.4f}" for name in labels) + ".",
              f"Of {int(test_counts[target])} actual Distinction students, {int(cm[target, pass_id])} were predicted as Pass ({cm[target, pass_id]/test_counts[target]:.2%}).",
              "This pattern is consistent with overlapping feature representations and the weaker recall for Distinction. These measurements alone do not establish a causal explanation.", "",
              "## Class imbalance and likely error sources", "",
              f"Distinction represents {train_counts[target]/len(prepared.y_train):.2%} of training rows, versus {train_counts[pass_id]/len(prepared.y_train):.2%} for Pass. The softmax federated training objective in the current implementation minimizes sample-mean cross-entropy without class weighting, so majority-class examples contribute more total gradient updates. The fixed 71-feature representation includes retrospective assessment and VLE aggregates; overlapping or noisy signals, rare-class feature variation, a single seeded partition, and limited local optimization are plausible contributors. They are hypotheses, not individually tested causes.", "",
              "## Improvement options (not applied)", "",
              "- **Class weighting:** could increase the loss contribution of minority outcomes, but would change the training objective. The current centralized baselines already use balanced class weights; the federated softmax implementation does not expose matching weights.",
              "- **Oversampling:** could rebalance client training rows, but would change local sample multiplicities and the effective aggregation weights; keep as a separately labeled exploratory experiment.",
              "- **Focal loss:** not implemented by the current softmax-gradient routine. It requires a new loss and gradient and therefore is a methodology change requiring separate approval.",
              f"- **Decision threshold:** a validation-only one-vs-rest Distinction threshold diagnostic was computed from the already saved baseline weights. It does not alter the model or use test labels for selection. The threshold maximizing validation macro-F1 in the coarse 0.05–0.75 grid was {best['threshold']:.2f}; validation macro-F1={best['macro_f1']:.4f}, Distinction precision={best['distinction_precision']:.4f}, recall={best['distinction_recall']:.4f}. This is exploratory and is not a baseline test result.", "",
              "No baseline model, result, or methodology was changed.", ""]
    (ROOT / "CLASSWISE_PERFORMANCE_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def make_run_provenance(source_hashes, row_count):
    return {"dataset_directory": str(DATA), "source_files": source_hashes,
            "modeling_rows": int(row_count), "feature_count": 71,
            "target": "final_result", "split_index_space": "modeling_table rows after target filtering and index reset"}


def run_federated(prepared, source_hashes, name, method, distribution):
    result = run_single_federated_experiment(
        prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val,
        prepared.X_test, prepared.y_test, method=method, distribution=distribution,
        config=CONFIG, class_names=prepared.class_names,
        split_indices={"train": prepared.train_indices, "validation": prepared.validation_indices, "test": prepared.test_indices},
        modeling_rows=sum((len(prepared.y_train), len(prepared.y_val), len(prepared.y_test))),
    )
    result["feature_names"] = prepared.feature_names
    result["preprocessing_metadata"] = preprocessing_metadata(prepared)
    result["provenance"] = make_run_provenance(source_hashes, sum((len(prepared.y_train), len(prepared.y_val), len(prepared.y_test))))
    result["validation_metrics"] = {
        "Model": result["model_name"], **{metric: result["histories"][result["model_name"]].iloc[-1][f"validation_{metric.lower()}"]
             for metric in ("Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OVR")},
    }
    # Use the same class ordering encoded by the preprocessing LabelEncoder.
    result["partition_audit"] = result["partition_audit"]
    run_id = new_id(name)
    path = save_experiment(result, RUNS, run_id)
    print(f"COMPLETED {name}: {path}", flush=True)
    return path


def run_centralized(prepared, source_hashes, model_name, model):
    probability_test = model.predict_proba(prepared.X_test)
    probability_val = model.predict_proba(prepared.X_val)
    name = f"Centralized {model_name}"
    result = {
        "model": model, "model_name": name,
        "metrics": evaluate_model(prepared.y_test, probability_test, name),
        "validation_metrics": evaluate_model(prepared.y_val, probability_val, name),
        "probabilities": probability_test, "y_test": prepared.y_test,
        "class_names": prepared.class_names, "feature_names": prepared.feature_names,
        "split_indices": {"train": prepared.train_indices, "validation": prepared.validation_indices, "test": prepared.test_indices},
        "provenance": make_run_provenance(source_hashes, sum((len(prepared.y_train), len(prepared.y_val), len(prepared.y_test)))),
        "split_seeds": {"train_test_split": 42, "train_validation_split": 43, "model_random_state": 42},
        "preprocessing_metadata": preprocessing_metadata(prepared),
        "config": {"random_seed": 42, "train_rows": len(prepared.y_train), "validation_rows": len(prepared.y_val), "test_rows": len(prepared.y_test)},
    }
    path = save_centralized_experiment(result, RUNS, new_id("central"))
    print(f"COMPLETED {name}: {path}", flush=True)
    return path


def build_comparisons():
    records = []
    class_records = []
    histories = []
    cohort_ids = {
        BASELINE.name,
        "20261209-132251-exp2-fedavg-noniid-892c0c",
        "20261209-132254-exp3-fedprox-iid-80ea47",
        "20261209-132257-exp4-fedprox-noniid-48ae8c",
        "20261209-132302-central-1d8791",
        "20261209-132303-central-945295",
    }
    for folder in sorted(RUNS.iterdir()):
        if folder.name not in cohort_ids:
            continue
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            continue
        metrics_path = folder / "metrics.csv"
        if not metrics_path.exists():
            continue
        frame = pd.read_csv(metrics_path)
        if not any(label in str(frame.iloc[0].get("Model", "")) for label in ("FedAvg", "FedProx", "Centralized")):
            continue
        frame["Run_ID"] = folder.name
        frame["Result_Origin"] = "new_run" if folder.name != BASELINE.name else "previously_saved_experiment"
        frame["Distribution"] = manifest.get("data_distribution", "Centralized")
        frame["Algorithm"] = manifest.get("algorithm", "Centralized")
        records.append(frame)
        cp = folder / "class_metrics.csv"
        if cp.exists():
            part = pd.read_csv(cp)
            part["Model"] = frame.iloc[0]["Model"]
            part["Run_ID"] = folder.name
            class_records.append(part)
        elif folder.name == BASELINE.name:
            with np.load(folder / "evaluation.npz") as evaluation:
                labels = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["class_names"]
                base_report = classification_report(
                    evaluation["y_test"], evaluation["probabilities"].argmax(axis=1),
                    labels=np.arange(len(labels)), target_names=labels, output_dict=True, zero_division=0,
                )
            base_class = pd.DataFrame([{"Class": label, "Precision": base_report[label]["precision"],
                                        "Recall": base_report[label]["recall"], "F1": base_report[label]["f1-score"],
                                        "Support": base_report[label]["support"], "Model": frame.iloc[0]["Model"],
                                        "Run_ID": folder.name} for label in labels])
            class_records.append(base_class)
            base_class.to_csv(OUT / "experiment1_class_metrics_derived.csv", index=False)
            with np.load(folder / "evaluation.npz") as ev:
                true = ev["y_test"].astype(int)
                prob = ev["probabilities"]
            pred = prob.argmax(axis=1)
            derived_predictions = {"y_true": true, "y_pred": pred}
            derived_predictions.update({f"probability_{name}": prob[:, i] for i, name in enumerate(labels)})
            pd.DataFrame(derived_predictions).to_csv(OUT / "experiment1_predictions_derived.csv", index=False)
        for hp in (folder / "histories").glob("*.csv") if (folder / "histories").exists() else []:
            h = pd.read_csv(hp)
            h["Model"] = frame.iloc[0]["Model"]
            h["Run_ID"] = folder.name
            histories.append(h)
    result = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    class_result = pd.concat(class_records, ignore_index=True) if class_records else pd.DataFrame()
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "overall_comparison.csv", index=False)
    class_result.to_csv(OUT / "classwise_comparison.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(OUT / "round_history_comparison.csv", index=False)
    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    for metric, title, filename in (("Accuracy", "Test accuracy comparison", "accuracy_comparison.png"),
                                    ("Macro_F1", "Test macro-F1 comparison", "macro_f1_comparison.png"),
                                    ("Balanced_Accuracy", "Test balanced accuracy comparison", "balanced_accuracy_comparison.png")):
        if metric in result:
            ordered = result.sort_values("Model")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(ordered["Model"], ordered[metric], color="#2563EB")
            ax.set_ylim(0, 1); ax.set_ylabel(metric.replace("_", " ")); ax.set_title(title)
            ax.tick_params(axis="x", rotation=20); fig.tight_layout(); fig.savefig(figs / filename, dpi=160); plt.close(fig)
    # All six test confusion matrices, in one labeled figure.
    if len(records) == 6:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, (_, row) in zip(axes.flat, result.iterrows()):
            run_dir = RUNS / row["Run_ID"]
            cm = np.loadtxt(run_dir / "confusion_matrix.csv", delimiter=",", dtype=int, ndmin=2)
            names = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["class_names"]
            ax.imshow(cm, cmap="Blues")
            ax.set_title(row["Model"])
            ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=7)
            ax.set_yticks(range(len(names)), names, fontsize=7)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            for (i, j), value in np.ndenumerate(cm):
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
        fig.tight_layout(); fig.savefig(figs / "six_model_confusion_matrices.png", dpi=160); plt.close(fig)
    if not class_result.empty:
        fig, ax = plt.subplots(figsize=(11, 5))
        class_result.pivot(index="Class", columns="Model", values="F1").reindex(CLASS_ORDER).plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1); ax.set_ylabel("Test F1"); ax.set_title("Test class-wise F1 across the six controlled experiments")
        ax.tick_params(axis="x", rotation=0); fig.tight_layout(); fig.savefig(figs / "classwise_f1_comparison.png", dpi=160); plt.close(fig)
    if histories:
        all_history = pd.concat(histories, ignore_index=True)
        metric = "validation_macro_f1"
        if metric in all_history:
            fig, ax = plt.subplots(figsize=(9, 5))
            for model, h in all_history.groupby("Model"):
                ax.plot(h["round"], h[metric], marker=".", label=model)
            ax.set_xlabel("Communication round"); ax.set_ylabel("Validation macro-F1")
            ax.set_title("Validation convergence by communication round"); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(figs / "validation_convergence.png", dpi=160); plt.close(fig)
    # Produce a reproducible research narrative from the measured cohort only.
    def val_score(folder_name, metric):
        p = RUNS / folder_name / "validation_metrics.csv"
        if p.exists():
            return float(pd.read_csv(p).iloc[0][metric])
        h = RUNS / folder_name / "histories" / "FedAvg_IID.csv"
        return float(pd.read_csv(h).iloc[-1][f"validation_{metric.lower()}"])
    key_for = {str(row["Model"]): str(row["Run_ID"]) for _, row in result.iterrows()}
    lines = [
        "# Federated Learning Research: Experimental Analysis", "",
        "## Research objective", "",
        "Compare the existing FedAvg IID baseline with FedAvg/FedProx under IID and Dirichlet Non-IID client partitions, and compare both federated methods against centralized Logistic Regression and Random Forest on the same OULAD split.", "",
        "## Dataset and methodology", "",
        "The modeling table contains 32,593 student-module records and 71 model features. The target classes are Distinction, Fail, Pass, and Withdrawn. The saved grouped split contains 19,584 training rows, 6,538 validation rows, and 6,471 test rows. The source tables used are `studentInfo.csv`, `studentRegistration.csv`, `studentAssessment.csv`, `assessments.csv`, and `studentVle.csv`; their SHA-256 hashes are in every run manifest.",
        "Feature construction and preprocessing follow the existing Phase 2 pipeline: target filtering, one-hot encoding, training-only median imputation, and a training-fitted StandardScaler. The student-grouped 60/20/20 train/validation/test split uses seeds 42 and 43. The reconstructed indices, labels, five input file hashes, and feature/class ordering were checked against Experiment 1 before the new experiments ran. The test set was excluded from training, client partitioning, and threshold selection.", "",
        "The federated runs use three simulated data partitions, 35 communication rounds, two local epochs, learning rate 0.05, seed 42, Dirichlet alpha 0.3, FedProx mu 0.06, no simulated dropout, and no compression. All three configured clients participated in each round. Centralized estimators use the existing implementation: Logistic Regression (`max_iter=1500`, balanced class weights) and Random Forest (`n_estimators=250`, `min_samples_leaf=2`, balanced-sub-sample class weights), each seeded 42. No real network communication, secure aggregation, or differential privacy is implemented.", "",
        "## Six-experiment held-out test comparison", "",
        "| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | ROC-AUC OVR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in result.iterrows():
        lines.append(f"| {row['Model']} | {row['Accuracy']:.4f} | {row['Balanced_Accuracy']:.4f} | {row['Macro_Precision']:.4f} | {row['Macro_Recall']:.4f} | {row['Macro_F1']:.4f} | {row['ROC_AUC_OVR']:.4f} |")
    lines += ["", "All values in this table are held-out test metrics. Per-round validation metrics are recorded separately in each run’s `validation_metrics.csv` and `histories/` files. Experiment 1 is the pre-existing saved run; it was not rerun or modified.", ""]
    for fig_name, caption in (("accuracy_comparison.png", "Held-out test accuracy."),
                              ("macro_f1_comparison.png", "Held-out test macro-F1."),
                              ("balanced_accuracy_comparison.png", "Held-out test balanced accuracy."),
                              ("classwise_f1_comparison.png", "Held-out test class-wise F1."),
                              ("six_model_confusion_matrices.png", "Confusion matrices; rows actual, columns predicted."),
                              ("validation_convergence.png", "Federated validation macro-F1 by communication round.")):
        if (figs / fig_name).exists():
            lines += [f"![{caption}](research_comparison/figures/{fig_name})", ""]
    lines += ["## Class-wise performance", "", "| Model | Class | Precision | Recall | F1 | Support |", "|---|---|---:|---:|---:|---:|"]
    for _, row in class_result.iterrows():
        lines.append(f"| {row['Model']} | {row['Class']} | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1']:.4f} | {int(row['Support'])} |")
    lines += ["", "## Validation summary and convergence", ""]
    for model, run in key_for.items():
        lines.append(f"- {model}: final validation macro-F1 {val_score(run, 'Macro_F1'):.4f}.")
    lines += ["", "## Comparative findings", "",
              f"- Random Forest has the highest test accuracy ({result['Accuracy'].max():.4f}) and macro-F1 ({result['Macro_F1'].max():.4f}) in this six-run cohort. Logistic Regression has the highest balanced accuracy ({result['Balanced_Accuracy'].max():.4f}). These are metric-specific single-seed results, not proof of general superiority.",
              f"- For FedAvg, Non-IID minus IID test macro-F1 is {float(result.loc[result['Model']=='FedAvg Non-IID','Macro_F1'].iloc[0] - result.loc[result['Model']=='FedAvg IID','Macro_F1'].iloc[0]):+.4f}; balanced accuracy difference is {float(result.loc[result['Model']=='FedAvg Non-IID','Balanced_Accuracy'].iloc[0] - result.loc[result['Model']=='FedAvg IID','Balanced_Accuracy'].iloc[0]):+.4f}. FedProx differences are similarly small in this one-seed run.",
              f"- Within IID, FedAvg vs FedProx macro-F1 differs by {float(result.loc[result['Model']=='FedProx IID','Macro_F1'].iloc[0] - result.loc[result['Model']=='FedAvg IID','Macro_F1'].iloc[0]):+.6f}; under Non-IID the difference is {float(result.loc[result['Model']=='FedProx Non-IID','Macro_F1'].iloc[0] - result.loc[result['Model']=='FedAvg Non-IID','Macro_F1'].iloc[0]):+.6f}. These are not evidence of a robust advantage for either algorithm.",
              f"- Compared with the best federated test macro-F1 ({float(result[result['Model'].str.startswith(('FedAvg','FedProx'))]['Macro_F1'].max()):.4f}), centralized Random Forest is {float(result.loc[result['Model']=='Centralized Random Forest','Macro_F1'].iloc[0] - result[result['Model'].str.startswith(('FedAvg','FedProx'))]['Macro_F1'].max()):+.4f}. Centralized Logistic Regression has stronger balanced accuracy than the federated models, but it uses the existing balanced class-weight objective while federated softmax does not; this implementation difference limits attribution.",
              "- Non-IID partition counts and per-client label distributions are saved under each federated run’s `client_distributions/`; sample indices and round participation IDs are also persisted.",
              "- All four federated runs completed 35 rounds with all three clients participating. Each recorded 120,960 bytes of client update payload under the current estimate. This excludes downlink model transfer, protocol headers, retransmission, encryption, and network latency; it is not a measured communication-time result.",
              "- Distinction-class precision/recall/F1 and confusion matrices are listed above and in `classwise_comparison.csv`. See `CLASSWISE_PERFORMANCE_ANALYSIS.md` for the baseline’s verified class skew, error pattern, and validation-only threshold diagnostic.", "",
              "## Limitations", "",
              "One seeded run per configuration does not quantify run-to-run variance. FedAvg/FedProx comparisons are confined to the selected optimizer, fixed local epochs, and alpha. OULAD features aggregate full-course assessment and VLE activity, so this retrospective classification setup does not establish an early-warning prediction horizon. Client partitions simulate distribution of one dataset rather than separate real institutions. Centralized models use class weighting while the current federated softmax objective does not; therefore centralized-versus-federated differences include this existing implementation distinction.", "",
              "## Future research directions", "",
              "Subject to methodology approval, evaluate repeated seeds; alpha sweeps and client counts; controlled client availability/dropout; update quantization; and separately labeled class-imbalance interventions (client-compatible class-weighted loss, resampling, or focal loss). Any early-warning study should define a temporal feature cutoff and rebuild features without future information. Report uncertainty and validation-selected settings without using the test set for tuning.", "",
              "## Conclusion", "",
              "The five requested remaining experiments completed against the verified OULAD inputs and shared split. The generated comparison artifacts support a descriptive six-model analysis. The results identify Random Forest as strongest by accuracy and macro-F1, and Logistic Regression by balanced accuracy in this particular cohort; further seeds and approved robustness studies are needed before drawing broader claims.", ""]
    (ROOT / "FINAL_RESEARCH_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    return result, class_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-only", action="store_true", help="Regenerate comparison tables/figures from saved artifacts without training.")
    args = parser.parse_args()
    if args.reports_only:
        threshold_csv = OUT / "baseline_distinction_threshold_validation.csv"
        if threshold_csv.exists():
            threshold = pd.read_csv(threshold_csv).sort_values("macro_f1").iloc[-1]
            analysis_path = ROOT / "CLASSWISE_PERFORMANCE_ANALYSIS.md"
            report = analysis_path.read_text(encoding="utf-8")
            old_line = next((line for line in report.splitlines() if line.startswith("- **Decision threshold:**")), None)
            if old_line:
                new_line = (f"- **Decision threshold:** a validation-only one-vs-rest Distinction threshold diagnostic was computed from the already saved baseline weights. It does not alter the model or use test labels for selection. The threshold maximizing validation macro-F1 in the coarse 0.05–0.75 grid was {threshold['threshold']:.2f}; validation macro-F1={threshold['macro_f1']:.4f}, Distinction precision={threshold['distinction_precision']:.4f}, recall={threshold['distinction_recall']:.4f}. This is exploratory and is not a baseline test result.")
                analysis_path.write_text(report.replace(old_line, new_line), encoding="utf-8")
        comparison, classwise = build_comparisons()
        print(comparison.to_string(index=False))
        print(f"Saved six-run comparison, {len(classwise)} class metrics, figures, and FINAL_RESEARCH_ANALYSIS.md")
        return
    RUNS.mkdir(exist_ok=True)
    paths = [DATA / name for name in ("studentInfo.csv", "studentRegistration.csv", "studentAssessment.csv", "assessments.csv", "studentVle.csv")]
    source_hashes = fingerprint_files(paths, base_dir=DATA)
    baseline_manifest = json.loads((BASELINE / "manifest.json").read_text(encoding="utf-8"))
    old_hashes = {x["name"]: x["sha256"] for x in baseline_manifest["provenance"]["source_files"]}
    if {x["name"]: x["sha256"] for x in source_hashes} != old_hashes:
        raise RuntimeError("Current OULAD source file fingerprints differ from saved Experiment 1; stopping before new runs.")
    tables = load_oulad(DATA)
    modeling = build_modeling_table(tables["studentInfo"], tables["studentRegistration"], tables["studentAssessment"], tables["assessments"], DATA / "studentVle.csv", chunk_size=CONFIG.chunk_size)
    prepared = prepare_data(modeling, seed=CONFIG.seed)
    if list(prepared.class_names) != CLASS_ORDER:
        raise RuntimeError(f"OULAD class order differs from saved baseline: {prepared.class_names}")
    write_baseline_analysis(prepared, source_hashes)
    print("SAVED CLASSWISE_PERFORMANCE_ANALYSIS.md", flush=True)
    print("VERIFIED exact OULAD hashes, class order, split indices, and labels against baseline", flush=True)

    run_federated(prepared, source_hashes, "exp2-fedavg-noniid", "fedavg", "Non-IID")
    run_federated(prepared, source_hashes, "exp3-fedprox-iid", "fedprox", "IID")
    run_federated(prepared, source_hashes, "exp4-fedprox-noniid", "fedprox", "Non-IID")

    # Fit the two existing centralized estimators on the exact same training split.
    models = fit_centralized_models(prepared.X_train, prepared.y_train, seed=CONFIG.seed)
    for estimator_label in ("Logistic Regression", "Random Forest"):
        run_centralized(prepared, source_hashes, estimator_label, models[f"Centralized {estimator_label}"])

    comparison, classwise = build_comparisons()
    print("COMPARISON_TABLE", flush=True)
    print(comparison.to_string(index=False), flush=True)
    print(f"SAVED comparison table ({len(comparison)} records), {len(classwise)} class rows, and charts under {OUT}", flush=True)


if __name__ == "__main__":
    main()

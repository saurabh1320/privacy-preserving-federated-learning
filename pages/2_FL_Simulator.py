from datetime import datetime
from pathlib import Path
from huggingface_hub import hf_hub_download
import uuid

import numpy as np
import streamlit as st

from dashboard.common import DATASET, RUNS, apply_theme, page_header
from fl_research.config import ExperimentConfig
from fl_research.data.features import build_modeling_table
from fl_research.data.loading import load_oulad
from fl_research.data.preprocessing import prepare_data
from fl_research.experiment_manager import fingerprint_files, save_experiment
from fl_research.experiments import run_single_federated_experiment


apply_theme()
page_header("FL Simulator", "Configure and launch one new federated run using the existing research pipeline.")
st.info("No experiment runs automatically. A submitted run executes synchronously on this machine; it is not a live network simulation.")

with st.form("experiment_config"):
    data_dir = st.text_input("OULAD data directory", value=str(DATASET))
    method_col, partition_col = st.columns(2)
    with method_col:
        method_label = st.selectbox("Federated algorithm", ["FedAvg", "FedProx"])
    with partition_col:
        distribution = st.selectbox("Client data distribution", ["IID", "Non-IID"])
    c1, c2, c3 = st.columns(3)
    with c1:
        n_clients = st.number_input("Simulated clients", min_value=2, max_value=20, value=3, step=1)
    with c2:
        rounds = st.number_input("Communication rounds", min_value=1, max_value=200, value=35, step=1)
    with c3:
        local_epochs = st.number_input("Local epochs per round", min_value=1, max_value=50, value=2, step=1)
    c4, c5, c6 = st.columns(3)
    with c4:
        alpha = st.number_input("Dirichlet alpha (used for Non-IID)", min_value=0.01, max_value=10.0, value=0.3, step=0.05)
    with c5:
        mu = st.number_input("FedProx mu (used for FedProx)", min_value=0.0, max_value=10.0, value=0.06, step=0.01)
    with c6:
        seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1)
    learning_rate = st.number_input("Learning rate", min_value=0.0001, max_value=1.0, value=0.05, step=0.01, format="%.4f")
    with st.expander("Robustness options"):
        dropout_rate = st.slider("Simulated client dropout probability", 0.0, 0.9, 0.0, 0.1)
        compression = st.checkbox("Compress client updates with int8 quantization", value=False)
    submitted = st.form_submit_button("Start experiment", type="primary", width="stretch")


if submitted:
    root = Path(data_dir).expanduser()

    required = [
        "studentInfo.csv",
        "studentRegistration.csv",
        "studentAssessment.csv",
        "assessments.csv",
    ]

    missing = [name for name in required if not (root / name).is_file()]

    if missing:
        st.error("Dataset is incomplete. Missing: " + ", ".join(missing))
    else:
        try:
            with st.spinner("Downloading and preparing OULAD dataset..."):

                root.mkdir(parents=True, exist_ok=True)

                vle_path = root / "studentVle.csv"

                if not vle_path.exists():
                    hf_hub_download(
                        repo_id="saurabh711/oulad-studentvle",
                        filename="studentVle.csv",
                        repo_type="dataset",
                        local_dir=str(root),
                    )

                if not vle_path.is_file():
                    raise FileNotFoundError("studentVle.csv download failed.")

                source_paths = [root / name for name in required] + [vle_path]

                source_files = fingerprint_files(source_paths, base_dir=root)

                tables = load_oulad(root)

                modeling_table = build_modeling_table(
                    tables["studentInfo"],
                    tables["studentRegistration"],
                    tables["studentAssessment"],
                    tables["assessments"],
                    vle_path,
                    chunk_size=500_000,
                )

                if source_files != fingerprint_files(source_paths, base_dir=root):
                    raise RuntimeError(
                        "An OULAD source file changed during data loading; results were not saved."
                    )

                prepared = prepare_data(modeling_table, seed=int(seed))

                config = ExperimentConfig(
                    n_clients=int(n_clients),
                    rounds=int(rounds),
                    local_epochs=int(local_epochs),
                    dirichlet_alpha=float(alpha),
                    fedprox_mu=float(mu),
                    learning_rate=float(learning_rate),
                    seed=int(seed),
                    dropout_rate=float(dropout_rate),
                    compression=bool(compression),
                )

                result = run_single_federated_experiment(
                    prepared.X_train, prepared.y_train,
                    prepared.X_val, prepared.y_val,
                    prepared.X_test, prepared.y_test,
                    method=method_label.lower(),
                    distribution=distribution,
                    config=config,
                    class_names=prepared.class_names,
                    split_indices={
                        "train": prepared.train_indices,
                        "validation": prepared.validation_indices,
                        "test": prepared.test_indices,
                    },
                    modeling_rows=len(modeling_table),
                )

                result["feature_names"] = prepared.feature_names

                def json_number(value):
                    number = float(value)
                    return number if np.isfinite(number) else None

                result["preprocessing_metadata"] = {
                    "target": "final_result",
                    "group_column_excluded": "id_student",
                    "imputation": "training-set median",
                    "scaler": "StandardScaler fit on training data",
                    "train_medians": {
                        str(k): json_number(v)
                        for k, v in prepared.train_medians.items()
                    },
                    "scaler_mean": [json_number(v) for v in prepared.scaler.mean_],
                    "scaler_scale": [json_number(v) for v in prepared.scaler.scale_],
                    "scaler_var": [json_number(v) for v in prepared.scaler.var_],
                }

                result["provenance"] = {
                    "dataset_directory": str(root.resolve()),
                    "source_files": source_files,
                    "modeling_rows": len(modeling_table),
                    "train_rows": len(prepared.y_train),
                    "validation_rows": len(prepared.y_val),
                    "test_rows": len(prepared.y_test),
                    "feature_count": len(prepared.feature_names),
                    "target": "final_result",
                    "split_index_space": "modeling_table rows after target filtering and index reset",
                }

                run_id = (
                    datetime.now().strftime("%Y%m%d-%H%M%S")
                    + "-"
                    + uuid.uuid4().hex[:6]
                )

                run_path = save_experiment(result, RUNS, run_id)

            st.session_state["active_run"] = {
                "run_id": run_id,
                "result": result,
                "class_names": prepared.class_names,
                "feature_count": len(prepared.feature_names),
                "train_size": len(prepared.y_train),
                "test_size": len(prepared.y_test),
            }

            st.success(f"Run completed and saved to {run_path.relative_to(RUNS.parent)}")
            st.dataframe(result["results"], hide_index=True, width="stretch")

        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            st.error(f"Experiment could not be completed: {exc}")

        except Exception as exc:
            st.error(
                f"Unexpected error while running the experiment: "
                f"{type(exc).__name__}: {exc}"
            )


st.subheader("Verified baseline defaults")
st.caption("Defaults match the notebook/report configuration. The selected client count, rounds, and hyperparameters are recorded with each new run.")

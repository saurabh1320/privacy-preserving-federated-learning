import json

import pandas as pd
import streamlit as st

from dashboard.common import COMPARISON, RUNS, apply_theme, classwise_cohort, page_header, research_cohort, round_history_cohort
from fl_research.experiment_manager import load_run_history
from fl_research.reporting import build_pdf_report


apply_theme()
page_header("Research Reports", "Export the verified six-experiment comparison and inspect reproducibility records.")

results = research_cohort()
if results.empty:
    st.info("The six-run comparison is not available yet.")
else:
    st.subheader("Six-experiment controlled comparison")
    st.dataframe(results, hide_index=True, width="stretch")
    st.download_button("Download comparison CSV", data=results.to_csv(index=False).encode("utf-8"),
                       file_name="six_experiment_comparison.csv", mime="text/csv", type="primary")
    classwise = classwise_cohort()
    if not classwise.empty:
        st.download_button("Download class-wise metrics CSV", data=classwise.to_csv(index=False).encode("utf-8"),
                           file_name="six_experiment_classwise_metrics.csv", mime="text/csv")
    rounds = round_history_cohort()
    if not rounds.empty:
        st.download_button("Download communication-round history CSV", data=rounds.to_csv(index=False).encode("utf-8"),
                           file_name="federated_round_history.csv", mime="text/csv")
    lines = [
        "Federated Learning Research Platform — controlled six-experiment comparison.",
        "Experiment 1 is the previously saved FedAvg IID run; Experiments 2–6 are newly executed runs.",
        "All six use one verified OULAD split and a single seed. Metrics below are held-out test metrics.",
        "Clients are simulated partitions. No real network communication, secure aggregation, or differential privacy is claimed.",
        "",
    ]
    metrics = ["Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OVR"]
    for _, row in results.iterrows():
        scores = ", ".join(f"{key}={row[key]:.6f}" for key in metrics)
        lines.append(f"{row['Model']} ({row['Run_ID']}): {scores}")
    pdf = build_pdf_report("Six Experiment Research Summary", lines)
    st.download_button("Download comparison summary as PDF", data=pdf,
                       file_name="six_experiment_research_summary.pdf", mime="application/pdf")
    final_report = COMPARISON.parent / "FINAL_RESEARCH_ANALYSIS.md"
    if final_report.exists():
        st.download_button("Download academic Markdown report", data=final_report.read_bytes(),
                           file_name="FINAL_RESEARCH_ANALYSIS.md", mime="text/markdown")

    configs = []
    for _, row in results.iterrows():
        manifest_path = RUNS / str(row["Run_ID"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        configs.append({"Model": row["Model"], "Run ID": row["Run_ID"],
                        "Algorithm": manifest.get("algorithm"),
                        "Distribution": manifest.get("data_distribution", "Centralized"),
                        "Configuration": json.dumps(manifest.get("config", {}), sort_keys=True),
                        "Model parameters": json.dumps(manifest.get("model_parameters", {}), sort_keys=True)})
    st.subheader("Experiment configurations")
    st.dataframe(pd.DataFrame(configs), hide_index=True, width="stretch")

st.subheader("Run history")
history = load_run_history(RUNS)
if history.empty:
    st.info("No new dashboard runs have been completed.")
else:
    st.dataframe(history, hide_index=True, width="stretch")
    with st.expander("Run configurations"):
        for manifest_path in sorted(RUNS.glob("*/manifest.json"), reverse=True):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                st.markdown(f"**{manifest.get('run_id')}** · {manifest.get('status')} · {manifest.get('created_at_utc')}")
                st.json(manifest.get("config", {}))
            except (OSError, ValueError):
                st.warning(f"Could not read manifest: {manifest_path.name}")

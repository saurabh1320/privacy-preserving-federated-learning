import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.common import RUNS, apply_theme, page_header, plot_layout


apply_theme()
page_header("Training Monitor", "Inspect communication-round history and validation progress from completed runs.")
st.info("Runs currently execute synchronously. This page displays completed history; it does not stream live training updates.")
st.caption("Round metrics are computed on the aggregated global model after each round. They are diagnostics and do not affect client updates or model selection.")

active = st.session_state.get("active_run")
run_dirs = sorted([p for p in RUNS.glob("*") if p.is_dir()], reverse=True) if RUNS.exists() else []
if not run_dirs:
    st.warning("No completed dashboard runs yet. Launch a run from FL Simulator to populate round history.")
    st.stop()

options = [p.name for p in run_dirs]
default = active["run_id"] if active and active["run_id"] in options else options[0]
run_id = st.selectbox("Experiment run", options, index=options.index(default))
run_path = RUNS / run_id
try:
    manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
    history_files = sorted((run_path / "histories").glob("*.csv"))
    if not history_files:
        st.error("This run does not contain round history.")
        st.stop()
    history = pd.read_csv(history_files[0])
except (OSError, ValueError) as exc:
    st.error(f"Could not read run history: {exc}")
    st.stop()

st.markdown(f"**Run status:** {manifest.get('status', 'unknown')} · **Origin:** {manifest.get('result_origin', 'unknown')} · **Run ID:** `{run_id}`")
config = manifest.get("config", {})
metrics = pd.read_csv(run_path / "metrics.csv")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Communication rounds", len(history))
c2.metric("Local epochs", config.get("local_epochs", "—"))
c3.metric("Final validation macro-F1", f"{history['validation_macro_f1'].iloc[-1]:.4f}" if "validation_macro_f1" in history and len(history) else "—")
c4.metric("Test accuracy", f"{metrics['Accuracy'].iloc[0]:.4f}" if "Accuracy" in metrics else "—")

if "validation_macro_f1" in history:
    st.plotly_chart(plot_layout(px.line(history, x="round", y="validation_macro_f1", markers=True,
        labels={"round": "Communication round", "validation_macro_f1": "Validation macro-F1"},
        title="Validation progress by communication round")), width="stretch")
if {"training_macro_f1", "validation_macro_f1"}.issubset(history.columns):
    macro = history.melt(
        id_vars="round", value_vars=["training_macro_f1", "validation_macro_f1"],
        var_name="split", value_name="macro_f1",
    )
    st.plotly_chart(plot_layout(px.line(macro, x="round", y="macro_f1", color="split", markers=True,
        title="Training and validation macro-F1 by round")), width="stretch")
if {"training_cross_entropy", "validation_cross_entropy"}.issubset(history.columns):
    st.subheader("Round-wise training and validation cross-entropy")
    losses = history.melt(
        id_vars="round", value_vars=["training_cross_entropy", "validation_cross_entropy"],
        var_name="split", value_name="cross_entropy",
    )
    st.plotly_chart(plot_layout(px.line(losses, x="round", y="cross_entropy", color="split", markers=True,
        title="Global-model cross-entropy after each round")), width="stretch")
if "active_clients" in history:
    participation = px.bar(history, x="round", y="active_clients",
        labels={"round": "Communication round", "active_clients": "Participating clients"},
        title="Client participation per round")
    participation.update_yaxes(range=[0, max(1, int(config.get("n_clients", 3))) + 0.5], dtick=1)
    st.plotly_chart(plot_layout(participation), width="stretch")
st.dataframe(history, hide_index=True, width="stretch")

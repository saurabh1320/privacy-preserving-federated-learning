import plotly.express as px
import streamlit as st

from dashboard.common import (RUNS, COMPARISON, apply_theme, classwise_cohort,
                              page_header, plot_layout, research_cohort, round_history_cohort)


apply_theme()
page_header("Model Comparison", "Compare centralized baselines with recorded and newly run federated models.")
results = research_cohort()
if results.empty:
    st.warning("No recorded or completed results are available.")
    st.stop()

algorithms = st.multiselect("Model family", sorted(results["Algorithm"].dropna().unique()), default=sorted(results["Algorithm"].dropna().unique()))
distributions = st.multiselect("Distribution", sorted(results["Distribution"].dropna().unique()), default=sorted(results["Distribution"].dropna().unique()))
view = results[results["Algorithm"].isin(algorithms) & results["Distribution"].isin(distributions)].copy()
view["Display"] = view["Model"].astype(str)
metrics = [c for c in ["Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OVR"] if c in view]
if not view.empty and metrics:
    long = view.melt(id_vars="Display", value_vars=metrics, var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Display", y="Score", color="Metric", barmode="group",
                 title="Six controlled experiments · held-out test metrics", range_y=[0, 1])
    fig.update_xaxes(tickangle=-18)
    st.plotly_chart(plot_layout(fig, height=520), width="stretch")
    st.dataframe(view.drop(columns="Display"), hide_index=True, width="stretch")
st.caption("Experiment 1 is the previously saved baseline. Experiments 2–6 are newly completed runs. This view excludes earlier smoke-test runs.")

st.subheader("Class-wise performance")
classes = classwise_cohort()
classes = classes[classes["Run_ID"].isin(view["Run_ID"])] if not classes.empty else classes
if not classes.empty:
    cf = classes.melt(id_vars=["Model", "Class"], value_vars=["Precision", "Recall", "F1"], var_name="Metric", value_name="Score")
    fig = px.bar(cf, x="Class", y="Score", color="Model", facet_col="Metric", barmode="group", range_y=[0, 1], title="Per-class test metrics")
    st.plotly_chart(plot_layout(fig, height=520), width="stretch")
    st.dataframe(classes, hide_index=True, width="stretch")

st.subheader("Confusion matrix")
if not view.empty:
    selected_model = st.selectbox("Experiment", view["Model"].tolist())
    selected = view[view["Model"] == selected_model].iloc[0]
    path = RUNS / str(selected["Run_ID"])
    if (path / "confusion_matrix.csv").exists():
        import json
        matrix = __import__("numpy").loadtxt(path / "confusion_matrix.csv", delimiter=",", dtype=int, ndmin=2)
        labels = json.loads((path / "manifest.json").read_text(encoding="utf-8"))["class_names"]
        fig = px.imshow(matrix, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                        labels={"x": "Predicted", "y": "Actual", "color": "Count"}, title=f"{selected_model} · held-out test set")
        st.plotly_chart(plot_layout(fig), width="stretch")

st.subheader("Federated validation convergence")
history = round_history_cohort()
if not history.empty:
    history = history[history["Run_ID"].isin(view["Run_ID"])]
    if not history.empty and "validation_macro_f1" in history:
        fig = px.line(history, x="round", y="validation_macro_f1", color="Model", markers=True,
                      labels={"round": "Communication round", "validation_macro_f1": "Validation macro-F1"})
        st.plotly_chart(plot_layout(fig), width="stretch")

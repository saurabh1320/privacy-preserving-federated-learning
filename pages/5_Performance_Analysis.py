import json

import numpy as np
import plotly.express as px
import streamlit as st

from dashboard.common import RUNS, apply_theme, classwise_cohort, page_header, plot_layout, research_cohort


apply_theme()
page_header("Performance Analysis", "Review aggregate and class-level model performance without mixing result provenance.")
results = research_cohort()
if results.empty:
    st.warning("No model results are available.")
    st.stop()
results["Option"] = results["Model"].astype(str)


option_to_index = {label: idx for idx, label in enumerate(results["Option"])}
selected = st.selectbox("Model result", list(option_to_index))
row = results.iloc[option_to_index[selected]]

metric_labels = [
    ("Accuracy", "Accuracy"), ("Balanced_Accuracy", "Balanced accuracy"),
    ("Macro_Precision", "Macro precision"), ("Macro_Recall", "Macro recall"),
    ("Macro_F1", "Macro F1"), ("ROC_AUC_OVR", "ROC-AUC OVR"),
]
cols = st.columns(3)
for i, (key, label) in enumerate(metric_labels):
    value = row.get(key)
    cols[i % 3].metric(label, f"{float(value):.4f}" if value is not None and np.isfinite(value) else "—")

st.subheader("Confusion matrix")
run_id = row.get("Run_ID")
cm_path = RUNS / str(run_id) / "confusion_matrix.csv" if run_id else None
if cm_path and cm_path.exists():
    matrix = np.loadtxt(cm_path, delimiter=",", dtype=int, ndmin=2)
    manifest = json.loads((cm_path.parent / "manifest.json").read_text(encoding="utf-8"))
    labels = manifest.get("class_names") or [f"Class {i}" for i in range(matrix.shape[0])]
    fig = px.imshow(matrix, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                    title=f"{row['Model']} - held-out test set")
    st.plotly_chart(plot_layout(fig), width="stretch")
else:
    st.info("Confusion matrix artifact is not available for this run.")

st.subheader("Class-wise metrics")
classwise = classwise_cohort()
if not classwise.empty:
    selected_classwise = classwise[classwise["Run_ID"] == run_id]
    st.dataframe(selected_classwise, hide_index=True, width="stretch")

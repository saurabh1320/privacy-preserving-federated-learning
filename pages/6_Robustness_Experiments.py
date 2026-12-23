import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.common import COLORS, RUNS, apply_theme, page_header, plot_layout, recorded_table, research_cohort
from fl_research.experiment_manager import load_run_history


apply_theme()
page_header("Robustness Experiments", "Explore recorded dropout, client-skew, and communication-compression experiments.")
st.info("All charts on this page show saved outputs embedded in the executed notebook. Opening this page does not launch any experiment.")

dropout = recorded_table("client_dropout.csv")
alpha = recorded_table("dirichlet_alpha.csv")
compression = recorded_table("communication_compression.csv")

if not dropout.empty:
    st.subheader("Client dropout")
    fig = px.line(dropout, x="Dropout_Rate", y=["Macro_F1", "Balanced_Accuracy"], markers=True,
                  labels={"Dropout_Rate": "Simulated client dropout rate", "value": "Test score", "variable": "Metric"},
                  title="FedProx Non-IID performance under simulated client availability")
    st.plotly_chart(plot_layout(fig), width="stretch")
    st.dataframe(dropout, hide_index=True, width="stretch")
    st.caption("The source experiment enforced at least two active clients per round. This is simulated availability, not secure-aggregation recovery.")
else:
    st.warning("Saved dropout output is unavailable.")

if not alpha.empty:
    st.subheader("Dirichlet alpha severity")
    fig = px.line(alpha, x="Dirichlet_Alpha", y=["Macro_F1", "Balanced_Accuracy"], markers=True,
                  log_x=True, labels={"Dirichlet_Alpha": "Dirichlet alpha (log scale)", "value": "Test score", "variable": "Metric"},
                  title="Recorded performance across Non-IID partition severity")
    st.plotly_chart(plot_layout(fig), width="stretch")
    st.dataframe(alpha, hide_index=True, width="stretch")
    st.caption("Smaller alpha generally creates stronger label skew. Each point is from the recorded single-seed execution.")
else:
    st.warning("Saved alpha-sweep output is unavailable.")

if not compression.empty:
    st.subheader("Model update compression")
    method = compression["Model"].str.extract(r"(float32|int8)")[0]
    chart_data = compression.assign(Format=method)
    left, right = st.columns(2)
    with left:
        fig = px.bar(chart_data, x="Format", y="Update_Bytes", color="Format",
                     color_discrete_map={"float32": COLORS["blue"], "int8": COLORS["teal"]},
                     title="Recorded client update payload (bytes)")
        st.plotly_chart(plot_layout(fig), width="stretch")
    with right:
        fig = px.bar(chart_data, x="Format", y="Macro_F1", color="Format",
                     color_discrete_map={"float32": COLORS["blue"], "int8": COLORS["teal"]},
                     title="Test macro-F1")
        st.plotly_chart(plot_layout(fig), width="stretch")
    st.dataframe(compression, hide_index=True, width="stretch")
    st.caption("Payload accounting excludes protocol headers, encryption, downlink weights, retransmissions, and network framing. Int8 compression is not differential privacy.")
else:
    st.warning("Saved compression output is unavailable.")

history = load_run_history(RUNS)
if not history.empty:
    st.subheader("New dashboard robustness runs")
    st.caption("These rows are new runs, separate from the notebook-recorded curves above. Configure dropout or compression in FL Simulator; use Non-IID to vary Dirichlet alpha.")
    metric_columns = ["Model", "Run_ID", "dropout_rate", "dirichlet_alpha", "compression",
                      "Accuracy", "Balanced_Accuracy", "Macro_F1", "Update_Bytes"]
    present_columns = [column for column in metric_columns if column in history]
    dropout_values = history.get("dropout_rate", pd.Series(0.0, index=history.index)).fillna(0)
    compression_values = history.get("compression", pd.Series(False, index=history.index)).fillna(False).astype(bool)
    alpha_values = history.get("dirichlet_alpha", pd.Series(0.3, index=history.index)).fillna(0.3)
    custom = history[
        (dropout_values > 0)
        | compression_values
        | ((alpha_values != 0.3) & history["Model"].str.contains("Non-IID", na=False))
    ]
    if not custom.empty:
        st.dataframe(custom[present_columns], hide_index=True, width="stretch")
    else:
        st.info("No dashboard-launched robustness configurations are saved yet.")

cohort = research_cohort()
if not cohort.empty:
    st.subheader("Measured IID and Non-IID comparison")
    federated = cohort[cohort["Model"].str.startswith(("FedAvg", "FedProx"))]
    if not federated.empty:
        fig = px.bar(federated, x="Model", y=["Macro_F1", "Balanced_Accuracy"], barmode="group",
                     title="Held-out test scores from the six-experiment cohort",
                     labels={"value": "Test score", "variable": "Metric"}, range_y=[0, 1])
        st.plotly_chart(plot_layout(fig), width="stretch")
        st.dataframe(federated[["Model", "Distribution", "Accuracy", "Balanced_Accuracy", "Macro_F1", "Run_ID"]],
                     hide_index=True, width="stretch")
    st.caption("The six-run program includes one alpha value (0.3), zero dropout, and no compression. The separate saved robustness curves above are clearly labeled as notebook-recorded results; this cohort does not add new dropout, alpha-sweep, or compression experiments.")

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dashboard.common import apply_theme

st.set_page_config(page_title="Federated Learning Research Platform", page_icon="◈", layout="wide")
apply_theme()

pages = {
    "Research Platform": [
        st.Page("dashboard/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/2_FL_Simulator.py", title="FL Simulator", icon=":material/tune:"),
        st.Page("pages/3_Training_Monitor.py", title="Training Monitor", icon=":material/query_stats:"),
        st.Page("pages/4_Model_Comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
        st.Page("pages/5_Performance_Analysis.py", title="Performance Analysis", icon=":material/monitoring:"),
        st.Page("pages/6_Robustness_Experiments.py", title="Robustness Experiments", icon=":material/shield:"),
        st.Page("pages/7_Research_Reports.py", title="Research Reports", icon=":material/description:"),
    ]
}
st.navigation(pages, position="sidebar").run()

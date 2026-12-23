"""Shared dashboard theme, recorded artifacts, and dataset helpers."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl_research.experiment_manager import load_run_history


ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "data" / "recorded"
RUNS = ROOT / "experiment_runs"
COMPARISON = ROOT / "research_comparison"
DATASET = ROOT / "open+university+learning+analytics+dataset"

COLORS = {
    "blue": "#2563EB",
    "navy": "#173B6C",
    "teal": "#0F766E",
    "orange": "#D97706",
    "purple": "#7C3AED",
    "red": "#DC2626",
}


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #F5F8FC; }
        [data-testid="stSidebar"] { background: #E8F0FC; border-right: 1px solid #D5E1F0; }
        [data-testid="stSidebar"] * { color: #173B6C; }
        .block-container { padding-top: 2rem; max-width: 1440px; }
        .hero { padding: 1.35rem 1.5rem; border-radius: 16px; background: linear-gradient(110deg,#FFFFFF,#EAF2FF); border: 1px solid #DCE7F5; margin-bottom: 1rem; }
        .hero h1 { margin: 0 0 .35rem 0; color: #173B6C; }
        .hero p { margin: 0; color: #526780; }
        div[data-testid="stMetric"] { background: white; border: 1px solid #DCE5EF; padding: 1rem; border-radius: 14px; box-shadow: 0 3px 12px rgba(27,55,90,.045); }
        div[data-testid="stMetricLabel"] { color: #526780; }
        div[data-testid="stMetricValue"] { color: #173B6C; }
        div.stButton > button[kind="primary"] { background: #2563EB; border-color: #2563EB; }
        .source-note { color: #60748B; font-size: .88rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def recorded_table(filename: str) -> pd.DataFrame:
    path = RECORDED / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner="Reading student summary...")
def student_summary() -> dict:
    path = DATASET / "studentInfo.csv"
    if not path.exists():
        return {"available": False}
    info = pd.read_csv(path, usecols=lambda col: col in {"final_result", "id_student"})
    return {
        "available": True,
        "rows": len(info),
        "unique_students": int(info["id_student"].nunique()),
        "classes": info["final_result"].value_counts(dropna=False).to_dict(),
        "columns": list(info.columns),
    }


def combined_results() -> pd.DataFrame:
    saved = recorded_table("model_comparison.csv")
    if saved.empty:
        saved["Result_Origin"] = pd.Series(dtype=str)
    else:
        saved["Result_Origin"] = "recorded_research"
        saved["Run_ID"] = "Notebook execution"
    runs = load_run_history(RUNS)
    if not runs.empty:
        runs["Result_Origin"] = "new_run"
        return pd.concat([saved, runs], ignore_index=True, sort=False)
    return saved


@st.cache_data(show_spinner=False)
def research_cohort() -> pd.DataFrame:
    path = COMPARISON / "overall_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def classwise_cohort() -> pd.DataFrame:
    path = COMPARISON / "classwise_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def round_history_cohort() -> pd.DataFrame:
    path = COMPARISON / "round_history_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def plot_layout(fig, *, height: int | None = None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font={"color": "#334155", "family": "Arial, sans-serif"},
        margin={"l": 16, "r": 16, "t": 46, "b": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        height=height,
    )
    fig.update_xaxes(showgrid=False, linecolor="#D7E1EC")
    fig.update_yaxes(gridcolor="#E8EEF5", zerolinecolor="#E8EEF5")
    return fig

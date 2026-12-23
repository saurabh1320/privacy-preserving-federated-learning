"""Feature engineering functions matching the executed research notebook."""

from pathlib import Path

import pandas as pd


KEYS = ["code_module", "code_presentation", "id_student"]


def registration_features(registration: pd.DataFrame) -> pd.DataFrame:
    reg = registration.copy()
    for col in ["date_registration", "date_unregistration"]:
        reg[col] = pd.to_numeric(reg[col], errors="coerce")
    reg["was_unregistered"] = reg["date_unregistration"].notna().astype(int)
    return reg[KEYS + ["date_registration", "date_unregistration", "was_unregistered"]]


def assessment_features(student_assessment: pd.DataFrame, assessments: pd.DataFrame) -> pd.DataFrame:
    joined = student_assessment.merge(assessments, on="id_assessment", how="left")
    joined["score"] = pd.to_numeric(joined["score"], errors="coerce")
    joined["submission_delay"] = (
        pd.to_numeric(joined["date_submitted"], errors="coerce")
        - pd.to_numeric(joined["date"], errors="coerce")
    )
    return (
        joined.groupby(KEYS)
        .agg(
            assessment_mean=("score", "mean"),
            assessment_std=("score", "std"),
            assessment_min=("score", "min"),
            assessment_max=("score", "max"),
            assessment_count=("score", "count"),
            mean_submission_day=("date_submitted", "mean"),
            mean_submission_delay=("submission_delay", "mean"),
        )
        .reset_index()
    )


def vle_features(vle_path: str | Path, chunk_size: int = 500_000) -> pd.DataFrame:
    """Aggregate VLE rows in chunks; preserves notebook's approximate site count."""
    parts = []
    for chunk in pd.read_csv(vle_path, chunksize=chunk_size):
        grouped = (
            chunk.groupby(KEYS)
            .agg(
                total_clicks=("sum_click", "sum"),
                vle_interactions=("sum_click", "size"),
                last_vle_day=("date", "max"),
                unique_sites_chunk=("id_site", "nunique"),
            )
            .reset_index()
        )
        parts.append(grouped)
    partial = pd.concat(parts, ignore_index=True)
    return (
        partial.groupby(KEYS)
        .agg(
            total_clicks=("total_clicks", "sum"),
            vle_interactions=("vle_interactions", "sum"),
            last_vle_day=("last_vle_day", "max"),
            unique_sites_approx=("unique_sites_chunk", "sum"),
        )
        .reset_index()
    )


def build_modeling_table(
    info: pd.DataFrame,
    registration: pd.DataFrame,
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
    vle_path: str | Path,
    chunk_size: int = 500_000,
) -> pd.DataFrame:
    """Join source/aggregate tables and retain rows with an observed target."""
    data = info.merge(registration_features(registration), on=KEYS, how="left")
    data = data.merge(assessment_features(student_assessment, assessments), on=KEYS, how="left")
    data = data.merge(vle_features(vle_path, chunk_size), on=KEYS, how="left")
    return data.dropna(subset=["final_result"]).reset_index(drop=True)

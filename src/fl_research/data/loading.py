"""Read OULAD source tables without assuming their contents."""

from pathlib import Path

import pandas as pd


OULAD_FILES = (
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentAssessment.csv",
    "assessments.csv",
    "studentVle.csv",
    "vle.csv",
    "courses.csv",
)
DEFAULT_TABLES = (
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentAssessment.csv",
    "assessments.csv",
)


def load_oulad(
    data_dir: str | Path, *, tables: tuple[str, ...] = DEFAULT_TABLES
) -> dict[str, pd.DataFrame]:
    """Load metadata tables; request the large studentVle log explicitly when needed."""
    root = Path(data_dir)
    return {Path(name).stem: pd.read_csv(root / name) for name in tables}

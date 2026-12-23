
"""Read OULAD source tables, downloading studentVle from Hugging Face when needed."""

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download


OULAD_REPO_ID = "saurabh711/oulad-studentvle"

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
    data_dir: str | Path,
    *,
    tables: tuple[str, ...] = DEFAULT_TABLES,
) -> dict[str, pd.DataFrame]:
    """Load local OULAD tables and fetch studentVle from Hugging Face if requested."""

    root = Path(data_dir)
    loaded_tables = {}

    for name in tables:
        local_path = root / name

        if local_path.exists():
            file_path = local_path
        elif name == "studentVle.csv":
            file_path = Path(
                hf_hub_download(
                    repo_id=OULAD_REPO_ID,
                    filename="studentVle.csv",
                    repo_type="dataset",
                )
            )
        else:
            raise FileNotFoundError(
                f"{name} was not found in {root}. Please upload the missing CSV."
            )

        loaded_tables[Path(name).stem] = pd.read_csv(file_path)

    return loaded_tables

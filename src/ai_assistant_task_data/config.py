"""Where the inputs live, and what never enters the training set."""

from __future__ import annotations

from pathlib import Path

from ai_assistant_task_data.fine_tuning import fine_tuning_repo_path

# Removed from training entirely, so the use-case test runs on material the
# model has never seen.  Content rows from these courses predate the hold-out
# and are dropped at merge; a task row from one is an error.
HELD_OUT_COURSES: frozenset[str] = frozenset({"os6_inf_prog", "gim1_rac_ikt"})

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

# The course dataset: one directory per course, each with a structure.json.
DEFAULT_DATASET_DIR = REPO_ROOT.parent / "PLCT-AI-Data-Unifier" / "dataset"

# Where the fine-tuning repo keeps its judged content files (laptop).
CONTENT_DATA_DIR = fine_tuning_repo_path() / "finetune-data-sept" / "td"


def course_of(row: dict) -> str:
    """The course a row came from: the first component of its `source`."""
    return row["source"].replace("\\", "/").split("/", 1)[0]

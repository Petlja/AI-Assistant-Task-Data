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

# One system message per activity (lecture arc + the whole activity): the
# context task requests are written against and later answered from.  This is
# where `astft gen-questions` writes it by default, run from the fine-tuning
# repo's root.
DEFAULT_QUESTIONS_FULL = (
    fine_tuning_repo_path() / "finetunedata" / "questions" / "questions_full.jsonl"
)

# The free local model for labelling, drafting and checking requests.
LOCAL_MODEL = "Qwen/Qwen3.8-27B-FP8"
# The teacher model, on Azure: target answers, and whatever the 27B writes badly.
TEACHER_MODEL = "gpt-5.4"


def course_of(row: dict) -> str:
    """The course a row came from: the first component of its `source`."""
    return row["source"].replace("\\", "/").split("/", 1)[0]

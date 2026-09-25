"""Reach the fine-tuning repo's code without depending on its package.

The content rows this repo adds to were built by AI-Assistant-Fine-Tuning, and
the task rows have to come out the same way: the same JSONL helpers, the same
teacher client, the same judge machinery.  A copy would drift from the code
that built the rows it is merged with, so the modules are imported from the
checkout itself.

It cannot be a dependency.  Its `pyproject.toml` pulls torch, vllm, trl and
bitsandbytes -- vllm has no Windows wheels -- and the GPU box re-syncs that
environment on every `uv run`, so carving a light install out of it is not an
option either.  The modules used here (`io_jsonl`, `judging`, `core`) need only
what this repo's own `pyproject.toml` installs, so the checkout goes on
`sys.path` and nothing heavier is ever imported from it.

The repos sit side by side.  Set AI_ASSISTANT_FINE_TUNING_PATH if they do not.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_PATH_ENV = "AI_ASSISTANT_FINE_TUNING_PATH"
DEFAULT_REPO_DIR_NAME = "AI-Assistant-Fine-Tuning"


def fine_tuning_repo_path() -> Path:
    """Locate the fine-tuning checkout: the env override, else the sibling."""
    override = os.environ.get(REPO_PATH_ENV)
    if override:
        return Path(override).expanduser().resolve()
    # .../AI-Assistant-Task-Data/src/ai_assistant_task_data/fine_tuning.py
    #     parents[2] = this repo, parents[3] = the directory holding both
    return Path(__file__).resolve().parents[3] / DEFAULT_REPO_DIR_NAME


def ensure_on_path() -> Path:
    """Put the fine-tuning checkout on sys.path, once, and return it."""
    repo = fine_tuning_repo_path()
    if not (repo / "ai_assistant_fine_tuning" / "__init__.py").exists():
        raise ImportError(
            f"The fine-tuning repo is not at {repo}.\n"
            f"The two repos are expected side by side:\n"
            f"    <parent>/{DEFAULT_REPO_DIR_NAME}\n"
            f"    <parent>/{Path(__file__).resolve().parents[2].name}\n"
            f"Set {REPO_PATH_ENV} to its path if they are not."
        )
    repo_str = str(repo)
    if repo_str not in sys.path:
        # Appended, not prepended: this repo's own modules keep priority.
        sys.path.append(repo_str)
    return repo

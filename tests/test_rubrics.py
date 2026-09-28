"""Every rubric file must load the way `astft judge --prompts` loads it."""

from pathlib import Path

import pytest

# First: importing the package puts the fine-tuning checkout on sys.path.
import ai_assistant_task_data  # noqa: F401, I001
from ai_assistant_fine_tuning.judging import load_prompts  # noqa: E402

RUBRICS = sorted((Path(__file__).parents[1] / "rubrics").glob("*.toml"))


def test_there_are_rubrics():
    assert RUBRICS


@pytest.mark.parametrize("path", RUBRICS, ids=lambda p: p.stem)
def test_rubric_loads_like_the_judge_loads_it(path):
    prompts = load_prompts(path)
    assert prompts["name"].startswith("task-")
    # A backslash at a line end is no continuation in a TOML ''' string: it
    # would reach the model as a literal character.
    assert not any("\\\n" in v for v in prompts.values())
    assert "substance_score" in prompts["score_prompt"]
    assert "language_score" in prompts["score_prompt"]

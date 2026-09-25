import pytest

from ai_assistant_task_data.merge import allocate, merge_rows, task_target


def row(course: str, question: str, mode: str = "repair", **extra) -> dict:
    return {
        "source": f"{course}/1_lekcija/1_1.md",
        "system_message": "material",
        "question": question,
        "answer": "the model's answer",
        "improved_answer": "the teacher's answer",
        "mode": mode,
        "substance_score": 80,
        "language_score": 90,
        **extra,
    }


def task_questions(rows: list[dict]) -> set[str]:
    return {r["question"] for r in rows if r["origin"] == "task"}


def test_allocate_is_even():
    assert allocate({"a": 10, "b": 10}, 6) == {"a": 3, "b": 3}


def test_allocate_hands_a_shortfall_to_the_others():
    assert allocate({"a": 1, "b": 10, "c": 10}, 9) == {"a": 1, "b": 4, "c": 4}


def test_allocate_caps_at_what_exists():
    assert allocate({"a": 2, "b": 3}, 100) == {"a": 2, "b": 3}


def test_task_target():
    assert task_target(900, 0.10) == 100
    assert task_target(900, 0.0) == 0


def test_held_out_content_is_dropped():
    content = [row("os6_inf_prog", "q1"), row("gim1_rac_ikt", "q2"), row("etit1_prog", "q3")]
    merged, dropped = merge_rows(content, {}, 0.0, 0)
    assert dropped == 2
    assert [r["question"] for r in merged] == ["q3"]


def test_held_out_task_rows_are_refused():
    with pytest.raises(ValueError, match="os6_inf_prog"):
        merge_rows([row("etit1_prog", "c")], {"tests": [row("os6_inf_prog", "t")]}, 0.5, 0)


def test_a_smaller_share_draws_a_subset_of_a_larger_one():
    content = [row("etit1_prog", f"c{i}") for i in range(90)]
    tasks = {
        "tests": [row("etit2_prog", f"t{i}") for i in range(40)],
        "homework": [row("etit2_prog", f"h{i}") for i in range(40)],
    }
    small, _ = merge_rows(content, tasks, 0.10, 0)
    large, _ = merge_rows(content, tasks, 0.25, 0)
    assert len(task_questions(small)) == 10
    assert len(task_questions(large)) == 30
    assert task_questions(small) <= task_questions(large)


def test_the_draw_ignores_file_order():
    content = [row("etit1_prog", f"c{i}") for i in range(90)]
    tests = [row("etit2_prog", f"t{i}") for i in range(40)]
    forward, _ = merge_rows(content, {"tests": tests}, 0.10, 0)
    backward, _ = merge_rows(content, {"tests": tests[::-1]}, 0.10, 0)
    assert task_questions(forward) == task_questions(backward)


def test_rows_are_tagged():
    merged, _ = merge_rows([row("etit1_prog", "c")], {"tests": [row("etit2_prog", "t")]}, 0.5, 0)
    assert [(r["origin"], r.get("use_case")) for r in merged] == [
        ("content", None),
        ("task", "tests"),
    ]

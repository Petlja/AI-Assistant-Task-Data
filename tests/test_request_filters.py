import click
import pytest

from ai_assistant_task_data.requests_gen import (
    code_problems,
    export_rows,
    load_activities,
    near_duplicates,
    opening,
    overused_openings,
    token_estimates,
)


@pytest.mark.parametrize(
    "request_text",
    [
        "Домаћи из WHERE, 6 задатака.",
        "Зашто се JPEG слика замути, а SVG лого не?",
        "Направи тест у Python-у",
        # Code and menu names, as gpt-5.4 wrote them in the pilot:
        "Тест о петљама `for` и `while`, и `range(pocetak, kraj, korak)`.",
        "План о подешавању позадине преко Control Panel, Browse и Fill.",
        "Домаћи: app.py, templates/static, GET/POST, cookies и session.",
    ],
)
def test_keywords_code_and_menus_in_latin_are_fine(request_text):
    assert "not_cyrillic" not in code_problems(request_text)


def test_serbian_in_latin_is_caught():
    assert "not_cyrillic" in code_problems("treba mi 6 pitanja iz ove lekcije")
    assert "not_cyrillic" in code_problems("Sastavi kratak test o vrstama blokova.")


def test_mixed_script_words_are_caught():
    # Seen in the 27B pilot: Latin letters inside Cyrillic words.
    assert "mixed_script" in code_problems("Дај аналогiju за један koncepат.")
    assert "mixed_script" not in code_problems("Тест о Python-у и SQLite-у.")


def test_grade_is_caught():
    assert "grade" in code_problems("Тест за трећи разред из ове лекције.")
    assert code_problems("План часа за 45 минута из ове лекције.") == []


def test_outcomes_are_fine_except_in_an_inclusive_request():
    plan = "План часа за ову лекцију, са исходима на почетку."
    assert code_problems(plan) == []
    adapted = "План часа, без снижавања исхода, за ученицу која теже чита."
    assert "outcomes_in_inclusive" in code_problems(adapted, inclusive=True)


def test_near_duplicates_point_to_the_earlier_request():
    texts = [
        "Направи тест од 10 питања из ове лекције са решењима.",
        "Домаћи из WHERE, 6 задатака.",
        "Направи тест од 10 питања из ове лекције, са решењима!",
    ]
    assert near_duplicates(texts) == {2: 0}


def test_bare_requests_are_not_near_duplicates_of_each_other():
    texts = [
        "План часа за ову лекцију.",
        "Направи тест од 10 питања из ове лекције са решењима.",
        "План часа за ову лекцију!",
        "Направи тест од 10 питања из ове лекције, са решењима!",
    ]
    assert near_duplicates(texts) == {2: 0, 3: 1}
    assert near_duplicates(texts, skip=frozenset({0, 2})) == {3: 1}


def test_token_estimates_split_the_lesson_from_the_arc():
    sm = "--- О ЛЕКЦИЈИ ---\n" + "а" * 2100 + "\n--- ГРАДИВО ---\n" + "б" * 4200
    est = token_estimates(sm)
    assert est["context_tokens"] > est["material_tokens"]
    assert 2000 <= est["material_tokens"] <= 2020
    assert token_estimates("без маркера")["material_tokens"] == token_estimates(
        "без маркера"
    )["context_tokens"]


def test_overused_openings():
    texts = ["Направи тест А"] * 6 + [f"ставка {i} текст" for i in range(94)]
    assert opening(texts[0]) == "направи тест"
    assert overused_openings(texts) == {"направи тест": 6}  # 5% of 100 is allowed
    # A small pool may repeat an opening twice.
    assert overused_openings(texts[4:24]) == {}


def test_export_keeps_only_kept_requests_with_their_context():
    checked = [
        {"id": "test-0001", "use_case": "test", "source": "etit1_prog/a.md",
         "course": "etit1_prog", "activity": "1.1", "bare": False,
         "inclusive": None, "request": "Тест.", "keep": True},
        {"id": "test-0002", "use_case": "test", "source": "etit1_prog/b.md",
         "course": "etit1_prog", "activity": "1.2", "bare": True,
         "inclusive": None, "request": "Тест!", "keep": False},
        {"id": "adaptation-0001", "use_case": "adaptation", "source": "etit1_prog/b.md",
         "course": "etit1_prog", "activity": "1.2", "bare": False,
         "inclusive": {"ask": "friendly"}, "request": "Прилагоди.", "keep": True},
    ]
    activities = {
        "etit1_prog/a.md": {"system_message": "лекција А"},
        "etit1_prog/b.md": {"system_message": "лекција Б"},
    }
    out = export_rows(checked, activities, "run-01")
    assert set(out) == {"test", "adaptation"}
    (row,) = out["test"]
    assert row["questions"] == ["Тест."] and row["system_message"] == "лекција А"
    assert row["recipe_id"] == "run-01/test-0001"
    assert out["adaptation"][0]["inclusive"] is True
    with pytest.raises(click.ClickException, match="held-out"):
        export_rows(checked, {}, "run-01")


def test_held_out_courses_are_never_loaded(tmp_path):
    import json

    path = tmp_path / "q.jsonl"
    rows = [
        {"source": "os6_inf_prog/a.md", "course": "os6_inf_prog", "activity": "1.1",
         "system_message": "m", "questions": ["q"]},
        {"source": "etit1_prog/a.md", "course": "etit1_prog", "activity": "1.1",
         "system_message": "m", "questions": ["q1"]},
        {"source": "etit1_prog/a.md", "course": "etit1_prog", "activity": "1.1",
         "system_message": "m", "questions": ["q2"]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert list(load_activities(path)) == ["etit1_prog/a.md"]
    with pytest.raises(click.UsageError, match="os6_inf_prog"):
        load_activities(path, ["os6_inf_prog"])

from collections import Counter

from ai_assistant_task_data.recipes import (
    PLAN_TIMES,
    USE_CASES,
    WHO,
    Activity,
    brief,
    draw_recipes,
    pool_sizes,
)


def activity(i: int, **suits) -> Activity:
    return Activity(
        source=f"etit1_prog/{i}.md",
        course="etit1_prog",
        activity=f"1.{i}",
        suits={uc: suits.get(uc, True) for uc in USE_CASES},
    )


def test_pool_sizes_add_up_and_follow_the_weights():
    sizes = pool_sizes(85)
    assert sum(sizes.values()) == 85
    assert sizes["adaptation"] == 5
    assert all(sizes[uc] == 20 for uc in ("test", "homework", "lesson_plan", "example"))
    assert sum(pool_sizes(7).values()) == 7


def test_one_pool_only():
    assert pool_sizes(5, ("lesson_plan",)) == {"lesson_plan": 5}
    recipes, _ = draw_recipes([activity(i) for i in range(30)], 5, 0, ("lesson_plan",))
    assert [r["use_case"] for r in recipes] == ["lesson_plan"] * 5
    # The pool draws the same recipes as it does inside a full run.
    full, _ = draw_recipes([activity(i) for i in range(30)], 45, 0)
    assert recipes == [r for r in full if r["use_case"] == "lesson_plan"][:5]


def test_one_request_per_activity_per_pool():
    recipes, short = draw_recipes([activity(i) for i in range(30)], 45, seed=0)
    assert not short
    for uc in USE_CASES:
        sources = [r["source"] for r in recipes if r["use_case"] == uc]
        assert len(sources) == len(set(sources))


def test_unsuitable_activities_are_skipped_and_shortfall_reported():
    acts = [activity(i, lesson_plan=(i < 3)) for i in range(20)]
    recipes, short = draw_recipes(acts, 45, seed=0)
    plans = [r for r in recipes if r["use_case"] == "lesson_plan"]
    assert {r["source"] for r in plans} <= {a.source for a in acts[:3]}
    assert short == {"lesson_plan": 7}


def test_same_seed_same_recipes():
    acts = [activity(i) for i in range(30)]
    assert draw_recipes(acts, 40, seed=3) == draw_recipes(acts, 40, seed=3)
    assert draw_recipes(acts, 40, seed=3) != draw_recipes(acts, 40, seed=4)


def test_a_larger_run_extends_a_smaller_one():
    acts = [activity(i) for i in range(60)]
    small, _ = draw_recipes(acts, 20, seed=0)
    large, _ = draw_recipes(acts, 40, seed=0)
    by_id = {r["id"]: r for r in large}
    assert all(by_id[r["id"]] == r for r in small)


def test_plan_time_is_mostly_unstated_never_a_phase_or_a_block():
    recipes, _ = draw_recipes([activity(i) for i in range(400)], 1800, seed=1)
    times = Counter(
        r["requirements"][0].removeprefix("time: ")
        for r in recipes
        if r["use_case"] == "lesson_plan" and not r["bare"]
    )
    assert set(times) == set(PLAN_TIMES)
    unstated = times["not stated: the teacher doesn't mention time"] / sum(times.values())
    assert 0.33 < unstated < 0.47


def test_bare_requests_are_a_share_of_every_pool_but_adaptation():
    recipes, _ = draw_recipes([activity(i) for i in range(400)], 1800, seed=0)
    for uc in ("test", "homework", "lesson_plan", "example"):
        pool = [r for r in recipes if r["use_case"] == uc]
        share = sum(r["bare"] for r in pool) / len(pool)
        assert 0.11 < share < 0.19, (uc, share)
    assert not any(r["bare"] for r in recipes if r["use_case"] == "adaptation")
    for r in recipes:
        if r["bare"]:
            assert r["requirements"] == [] and not r["inclusive"] and not r["also"]
            assert r["style"] in ("terse", "plain") and r["opening"] != "constraint"
            assert "says nothing else" in brief(r, 1)
        else:
            assert r["requirements"]


def test_adaptation_is_always_inclusive():
    recipes, _ = draw_recipes([activity(i) for i in range(60)], 90, seed=2)
    adaptations = [r for r in recipes if r["use_case"] == "adaptation"]
    assert adaptations
    assert all(r["inclusive"] for r in adaptations)


def test_inclusive_asks_simply_and_sometimes_names_what_it_means():
    recipes, _ = draw_recipes([activity(i) for i in range(400)], 1800, seed=0)
    inclusive = [r["inclusive"] for r in recipes if r["inclusive"]]
    assert {i["ask"] for i in inclusive} == {"friendly", "two_versions", "modification"}
    named = Counter(len(i["named"]) for i in inclusive)
    assert set(named) == {0, 1, 2}
    assert all(i["text"].startswith("the teacher asks") for i in inclusive)
    # One fixed phrase became "ученици који теже прате" in 59 of 60 requests.
    whos = Counter(i["who"] for i in inclusive)
    assert set(whos) == set(WHO)
    assert max(whos.values()) / len(inclusive) < 0.2


def test_the_add_ons_are_a_minority():
    recipes, _ = draw_recipes([activity(i) for i in range(400)], 1800, seed=0)
    others = [r for r in recipes if r["use_case"] != "adaptation"]
    inclusive = sum(bool(r["inclusive"]) for r in others) / len(others)
    assert 0.06 < inclusive < 0.11  # 10% of the 85% that aren't bare
    everything = sum(bool(r["inclusive"]) for r in recipes) / len(recipes)
    assert 0.10 < everything < 0.16  # with the adaptation pool: ~13%
    styles = Counter(r["style"] for r in recipes)
    assert set(styles) == {"terse", "plain", "list", "fuller"}


def test_opening_with_a_requirement_only_when_there_is_one():
    # Without a time, count or format the writer invented one ("У 3 кратка корака").
    recipes, _ = draw_recipes([activity(i) for i in range(400)], 1800, seed=0)
    constraint = [r for r in recipes if r["opening"] == "constraint"]
    assert constraint
    assert not any(r["use_case"] == "adaptation" for r in constraint)
    for r in constraint:
        assert any(
            any(ch.isdigit() for ch in q) and "not stated" not in q
            or q.startswith(("as a ", "only the flow", "a full lesson preparation"))
            for q in r["requirements"]
        ), r["requirements"]


def test_brief_says_what_not_how():
    recipes, _ = draw_recipes([activity(i) for i in range(10)], 5, seed=0)
    text = brief(recipes[0], 1)
    assert text.startswith("[1] Wants: ")
    assert "Requirements: " in text and "Style: " in text
    # English only: no Cyrillic wording for the writer to copy.
    assert not any("Ѐ" <= ch <= "ӿ" for ch in text)

"""Draw the recipe for every teacher request, in code.

Asked for "varied" requests, an LLM falls back on a few favourites, and a model
trained on them learns the favourites instead of the task.  So everything that
varies is decided here, by seeded draws over independent axes, and the writer
only puts a recipe into a teacher's words.  The recipe stays beside the request
so coverage can be counted; the answering model and the judge never see it.

A recipe is written in English on purpose.  It says *what* the teacher wants,
never how they would say it, so the writer has no Serbian wording to copy.

One request per activity per pool: a pool of a few hundred spread over ~1,200
activities never asks about the same lesson twice.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

# `adaptation` is the standalone inclusive request.  The other four can carry
# an inclusive add-on instead.
USE_CASES = ("test", "homework", "lesson_plan", "example", "adaptation")
POOL_WEIGHT = {
    "test": 1.0,
    "homework": 1.0,
    "lesson_plan": 1.0,
    "example": 1.0,
    # With the add-on below, inclusive requests are ~13% of all (2026-09-28;
    # at 0.5 and 0.12 they were 23% of run-01, more than "sometimes").
    "adaptation": 0.25,
}

WANTS = {
    "test": "a test, quiz or set of questions that checks what students "
    "learned in this lesson",
    "homework": "homework: tasks students do at home to practise this lesson",
    "lesson_plan": "a lesson plan for teaching this lesson",
    "example": "an example to use while teaching this lesson: a demonstration, "
    "an everyday analogy, a scenario, or a small program or model that "
    "illustrates one of its concepts",
    "adaptation": "advice on making this lesson, or one part of it, work for "
    "the students described below",
}

Draw = Callable[[random.Random], str]

REQUIREMENTS: dict[str, dict[str, Draw]] = {
    "test": {
        "count": lambda r: f"exactly {r.choice([4, 5, 6, 8, 10, 12, 15])} questions",
        "types": lambda r: r.choice(
            [
                "multiple-choice questions only",
                "a mix of multiple-choice and short-answer questions",
                "true/false statements",
                "questions where students fill in a missing part",
                "one practical task students do on the computer, plus a few questions",
            ]
        ),
        "key": lambda r: r.choice(
            [
                "with the correct answers (an answer key)",
                "without answers, ready to hand out to students",
            ]
        ),
        "time": lambda r: f"must fit in {r.choice([10, 15, 20, 30])} minutes",
        "graded": lambda r: r.choice(
            [
                "questions go from easier to harder",
                "questions spread evenly over three levels of difficulty",
            ]
        ),
        "scope": lambda r: "covers only one specific part of the lesson "
        "(the teacher names which, in the lesson's own terms)",
    },
    "homework": {
        "time": lambda r: f"doable in about {r.choice([15, 20, 30, 45])} minutes",
        "count": lambda r: f"{r.choice([2, 3, 4, 5, 6])} tasks",
        "not_class": lambda r: "different from the tasks done in class "
        "(the ones in the lesson)",
        "no_computer": lambda r: "doable without a computer at home",
        "graded": lambda r: "tasks go from easier to harder",
        "project": lambda r: "one small project students work on for "
        f"{r.choice(['a week', 'two weeks', 'a month'])}",
        "choice": lambda r: "students choose one of several tasks",
    },
    # The total time is not here: every plan gets one (`_plan_time`).
    # Method, forms of work, discussion questions, the three-level check and
    # differentiation follow what ZUOV tells teachers to ask an AI for in a
    # lesson preparation ("ВИ у образовању: припрема за час").
    "lesson_plan": {
        "kind": lambda r: r.choice(
            [
                "a lesson that introduces this material for the first time",
                "a review lesson that consolidates this material",
                "a practice lesson where students mostly work on tasks",
                "a systematization lesson that ties this material together",
            ]
        ),
        # What the teacher means by "a plan".  Without this requirement the
        # answer follows the one general outline the judge expects.
        "format": lambda r: r.choice(
            [
                "a full lesson preparation: the usual header (lesson type, goal, "
                "forms of work, methods, teaching aids), then the flow of the lesson",
                "only the flow of the lesson, phase by phase, with minutes",
                "as a table; the teacher names the columns they want",
                "as a short outline, not long text",
            ]
        ),
        "method": lambda r: "carried out mainly as "
        + r.choice(
            [
                "a discussion",
                "a demonstration by the teacher",
                "problem-solving",
                "a short research task for students",
                "cooperative learning in groups",
            ]
        ),
        "forms": lambda r: r.choice(
            [
                "includes work in pairs or small groups",
                "frontal work first, then individual work",
                "names the form of work for each phase (frontal, group, pair, "
                "individual)",
            ]
        ),
        "discussion": lambda r: "includes questions for discussion",
        "check": lambda r: r.choice(
            [
                "ends with a short check of what students learned",
                f"ends with a short check of {r.choice([6, 9])} questions spread "
                "evenly over three levels of difficulty",
            ]
        ),
        "differentiation": lambda r: "activities for students with different "
        "levels of prior knowledge",
        "computers": lambda r: "part of the lesson is students working on computers",
    },
    "example": {
        "situation": lambda r: r.choice(
            [
                "to open the lesson and get students interested",
                "an everyday-life analogy for one specific point of the lesson "
                "(the teacher names the point)",
                "something to show live on the projector",
                "something students try themselves right after seeing it",
            ]
        ),
        "only_lesson": lambda r: "uses only what this lesson has introduced "
        "(the teacher names it, in the lesson's own terms)",
        "questions": lambda r: f"plus {r.choice(['2', '3', '4', '5'])} questions to "
        "ask the class about it",
        "short": lambda r: f"short: takes at most {r.choice([5, 10])} minutes of class",
    },
    "adaptation": {
        "target": lambda r: "what to adapt: "
        + r.choice(
            [
                "the explanation of one specific part of the lesson",
                "the tasks in this lesson",
                "a worksheet for the student",
                "how to keep the student involved in the class activity",
            ]
        ),
    },
}

# The most common real request is the bare one: "Направи ми план часа за ову
# лекцију."  Drawn from the requirements below it almost never came out (1% of
# lesson plans, since every plan got a time), so a share of every pool but
# adaptation is drawn bare: no requirements, no time, no add-ons, a short
# style.  It is also where the answer has to fall back on the general outline.
BARE_RATE = 0.15
BARE_STYLE_WEIGHT = {"terse": 0.5, "plain": 0.5}

# How many requirements a request that is not bare carries.  A lesson plan
# also always has its time.
N_REQUIREMENTS = {1: 0.4, 2: 0.4, 3: 0.2}

STYLES = {
    "terse": "terse: one short line, like a quick note; may skip the verb",
    "plain": "one or two plain sentences",
    "list": "the requirements listed after a colon or on separate lines",
    "fuller": "a few sentences; any extra words must still be requirements, "
    "not backstory",
}
STYLE_WEIGHT = {"terse": 0.25, "plain": 0.40, "list": 0.20, "fuller": 0.15}

# How the request starts.  Left to itself, gpt-5.4 opened 12 of 40 pilot
# requests with the same two words, so the opening is drawn like everything else.
# Each names a move, not words: the writer still picks the words.
OPENINGS = {
    "thing": "open with the thing wanted, as a noun phrase, no verb first",
    "imperative": "open with an imperative verb",
    "need": "open by saying the teacher needs something",
    "question": "open with a question to the assistant",
    "topic": "open with the topic or the part of the lesson, then the request",
    "constraint": "open with a requirement (a time, a count, a format)",
}
# Imperatives ("Направи…", "Осмисли…") raised from 0.25 on 2026-09-28: the
# user wants more of them.
OPENING_WEIGHT = {
    "thing": 0.15,
    "imperative": 0.40,
    "need": 0.10,
    "question": 0.10,
    "topic": 0.15,
    "constraint": 0.10,
}

# A second request riding on the first.
ALSO = {
    "test": ["homework on the same material"],
    "homework": ["the solutions, for the teacher"],
    "lesson_plan": ["homework to give at the end of the lesson"],
    "example": ["a short task for students to do right after it"],
    "adaptation": [],
}
ALSO_RATE = 0.08

# --- inclusive -------------------------------------------------------------
# Sometimes a request also asks that the result work for students who have
# trouble keeping up.  Kept simple on purpose: every teacher means something
# different by it and every student needs something different, so the recipe
# says only how the teacher asks and, sometimes, what they have in mind.
INCLUSIVE_RATE = 0.10
INCLUSIVE_ASK = {
    "friendly": "the teacher asks for it to be inclusion-friendly: workable "
    "for {who}",
    "two_versions": "the teacher asks for two versions: the usual one, and one "
    "adapted for {who}",
    "modification": "the teacher asks what to change so that it also works for "
    "{who}",
}
# Who it is for, drawn per request.  With one fixed phrase, 59 of 60 inclusive
# requests in run-01 said "ученици који теже прате".  Neutral descriptions
# only, no diagnoses.
WHO = [
    "students who have trouble keeping up",
    "weaker students",
    "students who need more support",
    "students who work more slowly",
    "students who have trouble following a longer explanation",
    "students who find this material harder",
    "students with learning difficulties",
    "students who have trouble staying focused",
    "one student who has trouble keeping up",
]
ADAPTATIONS = [
    "shorter texts",
    "quick, short feedback to students",
    "working with a classmate",
    "time for students to say what they think and be heard",
    "work in smaller steps",
    "a worked example before the task",
]
# How many of those the teacher names; often none.
N_NAMED = {0: 0.4, 1: 0.3, 2: 0.3}


@dataclass(frozen=True)
class Activity:
    """One activity with its step-1 labels."""

    source: str
    course: str
    activity: str
    suits: dict[str, bool]


def _weighted(rng: random.Random, weights: dict) -> str:
    keys = sorted(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def pool_sizes(n: int, use_cases: tuple[str, ...] = USE_CASES) -> dict[str, int]:
    """Split `n` requests across the pools by weight (largest remainder)."""
    total = sum(POOL_WEIGHT[uc] for uc in use_cases)
    exact = {uc: n * POOL_WEIGHT[uc] / total for uc in use_cases}
    sizes = {uc: int(v) for uc, v in exact.items()}
    by_remainder = sorted(use_cases, key=lambda uc: (-(exact[uc] - sizes[uc]), uc))
    for uc in by_remainder[: n - sum(sizes.values())]:
        sizes[uc] += 1
    return sizes


# Rule 8.  One Petlja lesson file is one 45-minute class by design, so most
# teachers don't state a time at all; some say 45 minutes, a few want 30 (a
# short lesson, or its most important part).  Kept loose on purpose, so the
# model doesn't learn to fixate on a number: minutes are checked against the
# total only when the request states one.
PLAN_TIMES = {
    "not stated: the teacher doesn't mention time": 0.40,
    "45 minutes": 0.45,
    "30 minutes": 0.075,
    "30 minutes, on the most important part of the lesson": 0.075,
}


def _plan_time(rng: random.Random) -> str:
    """The time a lesson plan asks for.  One-phase and 90-minute requests
    (drawn from the 27B's class-time label until 2026-09-28) are gone: the
    label called 52% of lessons "part of a class", and half the plans came out
    as "only the final 10 minutes"."""
    return _weighted(rng, PLAN_TIMES)


def _inclusive(rng: random.Random) -> dict:
    ask = _weighted(rng, dict.fromkeys(INCLUSIVE_ASK, 1.0))
    who = rng.choice(WHO)
    named = rng.sample(ADAPTATIONS, int(_weighted(rng, {str(n): w for n, w in N_NAMED.items()})))
    text = INCLUSIVE_ASK[ask].format(who=who)
    if named:
        text += f"; the teacher mentions what they have in mind: {', '.join(named)}"
    return {"ask": ask, "who": who, "named": named, "text": text}


_FORMATS = ("as a ", "only the flow", "a full lesson preparation")


def _openings_for(requirements: list[str]) -> dict[str, float]:
    """Opening with a requirement needs a time, a count or a format to open
    with.  Without one the writer made one up ("У 3 кратка корака…")."""
    concrete = any(
        re.search(r"\d", q) and "not stated" not in q or q.startswith(_FORMATS)
        for q in requirements
    )
    if concrete:
        return OPENING_WEIGHT
    return {k: w for k, w in OPENING_WEIGHT.items() if k != "constraint"}


def draw_one(rng: random.Random, use_case: str, activity: Activity) -> dict:
    """One recipe for one activity."""
    base = {
        "use_case": use_case,
        "source": activity.source,
        "course": activity.course,
        "activity": activity.activity,
    }
    if use_case != "adaptation" and rng.random() < BARE_RATE:
        return base | {
            "bare": True,
            "requirements": [],
            "inclusive": None,
            "also": None,
            "style": _weighted(rng, BARE_STYLE_WEIGHT),
            # No requirement to open with.
            "opening": _weighted(
                rng, {k: w for k, w in OPENING_WEIGHT.items() if k != "constraint"}
            ),
        }

    requirements: list[str] = []
    if use_case == "lesson_plan":
        requirements.append("time: " + _plan_time(rng))
    options = REQUIREMENTS[use_case]
    if use_case == "adaptation":
        keys = list(options)
    else:
        k = int(_weighted(rng, {str(n): w for n, w in N_REQUIREMENTS.items()}))
        keys = rng.sample(sorted(options), min(k, len(options)))
    requirements += [options[key](rng) for key in keys]

    inclusive = None
    if use_case == "adaptation" or rng.random() < INCLUSIVE_RATE:
        inclusive = _inclusive(rng)

    also = None
    if ALSO[use_case] and rng.random() < ALSO_RATE:
        also = rng.choice(ALSO[use_case])

    return base | {
        "bare": False,
        "requirements": requirements,
        "inclusive": inclusive,
        "also": also,
        "style": _weighted(rng, STYLE_WEIGHT),
        "opening": _weighted(rng, _openings_for(requirements)),
    }


def draw_recipes(
    activities: list[Activity],
    n: int,
    seed: int,
    use_cases: tuple[str, ...] = USE_CASES,
) -> tuple[list[dict], dict[str, int]]:
    """Recipes for `n` requests, one per activity per pool.

    Each pool is drawn from its own seeded stream, so adding a pool or
    resizing one never changes what another pool draws.  Returns the recipes
    and, per pool, how many it fell short because too few activities suit it.
    """
    recipes: list[dict] = []
    short: dict[str, int] = {}
    for use_case, size in pool_sizes(n, use_cases).items():
        rng = random.Random(f"{seed}/{use_case}")
        eligible = sorted(
            (a for a in activities if a.suits.get(use_case)), key=lambda a: a.source
        )
        rng.shuffle(eligible)
        for i, activity in enumerate(eligible[:size], 1):
            recipes.append({"id": f"{use_case}-{i:04d}", **draw_one(rng, use_case, activity)})
        if len(eligible) < size:
            short[use_case] = size - len(eligible)
    return recipes, short


def brief(recipe: dict, number: int) -> str:
    """The recipe as the writer reads it: what the teacher wants, in English."""
    lines = [f"[{number}] Wants: {WANTS[recipe['use_case']]}"]
    reqs = recipe["requirements"]
    lines.append(
        "    Requirements: "
        + (
            "; ".join(reqs)
            if reqs
            else "none: the teacher asks for it in a few words and says nothing else"
        )
    )
    if recipe["inclusive"]:
        lines.append(f"    Inclusive: {recipe['inclusive']['text']}")
    if recipe["also"]:
        lines.append(f"    Also asks for: {recipe['also']}")
    lines.append(f"    Style: {STYLES[recipe['style']]}")
    lines.append(f"    Opening: {OPENINGS[recipe['opening']]}")
    return "\n".join(lines)


def recipe_summary(recipe: dict) -> str:
    """One line for a human reading the drafts."""
    parts = list(recipe["requirements"]) or ["bare: no requirements"]
    if recipe["inclusive"]:
        named = recipe["inclusive"]["named"]
        parts.append(
            f"inclusive ({recipe['inclusive']['ask']}"
            + (f": {', '.join(named)}" if named else "")
            + ")"
        )
    if recipe["also"]:
        parts.append(f"also: {recipe['also']}")
    parts.append(f"style: {recipe['style']}")
    parts.append(f"opening: {recipe['opening']}")
    return "; ".join(parts)

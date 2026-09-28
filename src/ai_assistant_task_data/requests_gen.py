"""Teacher requests for the task rows: label -> draw -> write -> check.

    label   27B, greedy   which use cases each activity suits, and how much
                          class time it fills
    draw    code          one recipe per request (recipes.py)
    write   27B, sampled  the recipe put into a teacher's words
    check   27B, greedy   does the request carry its recipe and keep the style
                          rules; then code drops near-duplicates and flags
                          over-used openings

All three model stages run on the local vLLM server, so they cost nothing but
GPU time.  Each one sends the activity first, in the same words, so the
server's prefix cache reuses it across stages.

The activities and their context come from the fine-tuning repo's
`questions_full.jsonl`: one system message per activity, holding the lecture
arc and the whole activity.  That is the context the request is answered from
later, so a request written against it can only need what the answer will see.

Every stage writes `<output>.stats.json` beside its output: calls, failures,
wall time and tokens, so a pilot tells how long the full run will take.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import click
from ai_assistant_fine_tuning.core import (
    CHARS_PER_TOKEN,
    DEFAULT_VLLM_API_KEY,
    DEFAULT_VLLM_BASE_URL,
    _parse_with_backoff,
    build_teacher_client,
)
from ai_assistant_fine_tuning.io_jsonl import read_jsonl, write_jsonl
from openai import OpenAI
from pydantic import BaseModel

from ai_assistant_task_data.config import (
    DEFAULT_QUESTIONS_FULL,
    HELD_OUT_COURSES,
    LOCAL_MODEL,
    TEACHER_MODEL,
)
from ai_assistant_task_data.recipes import (
    USE_CASES,
    Activity,
    brief,
    draw_recipes,
    recipe_summary,
)

logger = logging.getLogger(__name__)
# One INFO line per HTTP call buries the progress lines.
logging.getLogger("httpx").setLevel(logging.WARNING)

LOCAL_TIMEOUT = 300.0
LOCAL_CONCURRENCY = 16  # the server runs --max-num-seqs 16
AZURE_CONCURRENCY = 4  # a shared deployment
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM = (
    "You help build training data for an AI teaching assistant used by "
    "teachers in Serbia on the Petlja platform."
)

# Identical at the start of every stage's prompt, so the prefix cache hits.
MATERIAL = "Lesson material (the teacher and the assistant both see it):\n\n{material}\n\n"

LABEL_PROMPT = """\
The material above is one activity of a lesson, after a summary of the whole \
lecture.  Answer about THIS activity (the part under ГРАДИВО), not the lecture.

For each kind of teacher request, say whether a teacher could sensibly ask \
for it about this activity and get a good answer from this material alone:
  test        - there is enough content to ask several questions about
  homework    - there is something students can practise at home
  lesson_plan - it can be taught as a lesson (not just a quiz, a list of links \
or a short note)
  example     - there is a concept, command or procedure an example could \
illustrate
  adaptation  - there is content a student could struggle with, so adapting it \
makes sense
"""

WRITE_PROMPT = """\
Teachers in Serbia type requests to an AI teaching assistant while looking at \
the lesson above.  The assistant sees the same lesson.  Write {n} such \
request(s), one per brief below.

A brief says WHAT the teacher wants, in English.  Say it the way a real \
teacher would type it, in your own words.  Do not translate the brief.

Rules:
1. Serbian, ekavian, Cyrillic script only.  Keywords, commands, file formats \
and program names stay as the lesson writes them (for example WHERE, SVG, \
Python).
2. No backstory.  Every detail must change what the assistant should answer.  \
A teacher does not say who they are, how long they have taught, who they are \
replacing, or which class section it is.
3. Never state the grade or school year.  The assistant already knows the \
course.
4. Refer to the lesson clearly and briefly.  Where the brief asks for one \
specific part, name that one part in the lesson's own terms; otherwise the \
lesson is just "ова лекција" or its topic in a few words.  Do not list what \
the lesson covers and do not quote its title: the assistant already sees it.
5. Describe students the brief's Inclusive line mentions in the brief's own \
terms, plainly and kindly, in your own Serbian words.  Never diagnose.  In \
such a request the lesson's outcomes \
stay as they are and go unsaid: never mention outcomes (исходи) or \
standards, or whether they change for the student.  Other requests may \
mention the lesson's outcomes.
6. Ask only for what the brief says.  Every requirement in the brief must be \
in the request, stated outright or clearly implied.
7. Start each request the way its brief's Opening line says, and match its \
Style line.
8. Everything the request relies on must be in the lesson above.

Briefs:
{briefs}

Return one request per brief, with its number.
"""

CHECK_PROMPT = """\
Below is a teacher's request to an AI teaching assistant, written for \
training data from a brief.  Check it.

Brief (what the request should ask for):
{brief}

Request:
<<<
{request}
>>>

asks_for_use_case: does it ask for what the brief's "Wants" line says?
missing_requirements: requirements from the brief that the request does not \
carry, stated or clearly implied.  Empty if none.
answerable: can the assistant answer it well from the lesson material above?  \
False if it relies on something that is not there.
problems: every one of these that applies, else an empty list:
  backstory        - personal details that don't change the answer (who the \
teacher is, which class section, their day)
  grade            - states the grade or school year
  outcomes_change - in a request about a student's difficulty: mentions \
outcomes or standards, or whether they change for the student (elsewhere, \
mentioning the lesson's outcomes is fine)
  not_cyrillic    - Serbian written in Latin script (keywords and file \
formats in Latin are fine)
  not_serbian      - ijekavian, Croatian, Bosnian or Russian words or forms, \
or broken Serbian
  loaded_words     - a diagnosis, or dramatic or negative words for a student
  unclear          - a reference the reader has to guess
  unnatural        - no teacher would type it like this (sounds translated, \
stiff, or copies the brief)
"""


# ---------------------------------------------------------------------------
# Response formats
# ---------------------------------------------------------------------------


class ActivityLabel(BaseModel):
    test: bool
    homework: bool
    lesson_plan: bool
    example: bool
    adaptation: bool


class WrittenRequest(BaseModel):
    brief: int
    request: str


class WrittenRequests(BaseModel):
    requests: list[WrittenRequest]


Problem = Literal[
    "backstory",
    "grade",
    "outcomes_change",
    "not_cyrillic",
    "not_serbian",
    "loaded_words",
    "unclear",
    "unnatural",
]


class RequestCheck(BaseModel):
    asks_for_use_case: bool
    missing_requirements: list[str]
    answerable: bool
    problems: list[Problem]


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------


def local_client(base_url: str) -> OpenAI:
    # max_retries=0: a timeout on our own box means a looping generation, and
    # a retry would only repeat it.  The job is logged as failed instead.
    return OpenAI(
        base_url=base_url,
        api_key=DEFAULT_VLLM_API_KEY,
        timeout=LOCAL_TIMEOUT,
        max_retries=0,
    )


def make_client(azure: bool, base_url: str) -> OpenAI:
    return build_teacher_client() if azure else local_client(base_url)


def ask(
    client: OpenAI,
    model: str,
    material: str,
    prompt: str,
    response_format: type[BaseModel],
    temperature: float,
    azure: bool = False,
) -> tuple[Any, Any]:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": MATERIAL.format(material=material) + prompt},
    ]
    if azure:
        # gpt-5.x takes only the default temperature (see the judge), and the
        # shared deployment can push back, so this call backs off.
        response = _parse_with_backoff(
            client, model=model, messages=messages, response_format=response_format
        )
    else:
        kwargs: dict[str, Any] = {"top_p": 0.95} if temperature > 0 else {}
        response = client.beta.chat.completions.parse(
            model=model,
            messages=messages,
            response_format=response_format,
            temperature=temperature,
            extra_body=NO_THINKING,
            **kwargs,
        )
    return response.choices[0].message.parsed, response.usage


class Stats:
    """Calls, failures, wall time and tokens for one stage."""

    def __init__(self, stage: str, model: str) -> None:
        self.data: dict[str, Any] = {
            "stage": stage,
            "model": model,
            "calls": 0,
            "failed": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        self._t0 = time.time()

    def add(self, usage: Any) -> None:
        self.data["calls"] += 1
        if usage is not None:
            self.data["prompt_tokens"] += usage.prompt_tokens or 0
            self.data["completion_tokens"] += usage.completion_tokens or 0

    def fail(self) -> None:
        self.data["failed"] += 1

    def finish(self, output: Path, **extra: Any) -> dict:
        self.data["wall_s"] = round(time.time() - self._t0, 1)
        self.data.update(extra)
        path = output.with_name(output.name + ".stats.json")
        path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        click.echo(
            f"\n{self.data['stage']}: {self.data['calls']} calls, "
            f"{self.data['failed']} failed, {self.data['wall_s']}s, "
            f"{self.data['prompt_tokens']:,} prompt + "
            f"{self.data['completion_tokens']:,} completion tokens -> {path.name}"
        )
        return self.data


def fan_out(
    jobs: list[Any],
    work: Callable[[Any], Any],
    concurrency: int,
    label: Callable[[Any], str],
) -> Iterable[tuple[Any, Any, Exception | None]]:
    """Run `work` over `jobs` in threads; yield (job, result, error) as they land."""
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(work, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result, error = future.result(), None
            except Exception as exc:  # one bad call must not stop the stage
                result, error = None, exc
                logger.warning("%s failed: %s", label(job), exc)
            status = "error: " + str(error)[:120] if error else "ok"
            click.echo(f"  [{done:>4}/{len(jobs)}] {label(job)}  {status}")
            yield job, result, error


# ---------------------------------------------------------------------------
# Activities
# ---------------------------------------------------------------------------


# Which activities get requests, by length (estimated tokens; set 2026-09-28
# from the 1,206 activities outside the held-out courses):
# - One lesson file is one 45-minute class by design.  Lesson text under
#   1,000 tokens (~350 words) is almost never a whole lesson: chapter intros
#   ("Petlje_00_uvod"), sub-pages split off a lesson ("78a_upis_u_binarnu"),
#   short exercise notes ("E10/E103").  138 activities.
# - A context over 8,000 tokens (lecture arc + activity) is slow to answer and
#   judge, and a long answer on top risks the row being dropped at make-sft.
#   81 activities.
MIN_MATERIAL_TOKENS = 1000
MAX_CONTEXT_TOKENS = 8000
_MATERIAL_MARK = "--- ГРАДИВО ---"


def token_estimates(system_message: str) -> dict[str, int]:
    """Estimated tokens of the whole context, and of the lesson text alone
    (what follows the material marker; the lecture arc precedes it)."""
    at = system_message.find(_MATERIAL_MARK)
    material = system_message[at:] if at >= 0 else system_message
    return {
        "context_tokens": round(len(system_message) / CHARS_PER_TOKEN),
        "material_tokens": round(len(material) / CHARS_PER_TOKEN),
    }


def load_activities(questions: Path, courses: Iterable[str] = ()) -> dict[str, dict]:
    """One record per activity (by `source`) from a questions_full file.

    Held-out courses are never returned: nothing is generated from them.
    """
    wanted = set(courses)
    leaked = sorted(wanted & HELD_OUT_COURSES)
    if leaked:
        raise click.UsageError(f"held-out course(s) requested: {', '.join(leaked)}")
    activities: dict[str, dict] = {}
    for r in read_jsonl(questions):
        if r["course"] in HELD_OUT_COURSES:
            continue
        if wanted and r["course"] not in wanted:
            continue
        activities.setdefault(
            r["source"],
            {
                "source": r["source"],
                "course": r["course"],
                "activity": r["activity"],
                "system_message": r["system_message"],
            },
        )
    return activities


# ---------------------------------------------------------------------------
# Code checks (no model)
# ---------------------------------------------------------------------------

_WORD = re.compile(r"\w+", re.UNICODE)
_GRADE = re.compile(r"разред", re.IGNORECASE)
# Outcomes are fine to mention, except in a request about a student's
# difficulty: there they stay implicit, so nothing suggests they change.
_OUTCOMES = re.compile(r"исход|стандард", re.IGNORECASE)
_CODE_SPAN = re.compile(r"`[^`]*`")
_SERBIAN_DIACRITIC = re.compile(r"[čćžšđ]", re.IGNORECASE)

# Serbian words that a Latin-script request cannot avoid.  Counting Latin
# letters instead flagged 9 of 40 good pilot requests for code and menu names
# (`range`, while, Control Panel, cookies), which a Cyrillic request carries too.
SERBIAN_LATIN_WORDS = frozenset(
    "i u da za na se od iz sa o ili je su nije mi me ti ove ova ovu ovo ovaj "
    "lekcije lekciju lekcija lekciji cas casa čas časa ucenike ucenici učenike "
    "učenici pitanja zadatak zadatke zadataka treba daj napravi sastavi "
    "pripremi molim kako koji koje sto šta".split()
)


def serbian_latin_words(text: str) -> list[str]:
    """Serbian words written in Latin script, outside `code spans`."""
    words = _WORD.findall(_CODE_SPAN.sub(" ", text))
    return [
        w
        for w in words
        if w.isascii() and w.lower() in SERBIAN_LATIN_WORDS
        or (_SERBIAN_DIACRITIC.search(w) and not re.search(r"[Ѐ-ӿ]", w))
    ]


_MIXED_WORD = re.compile(r"\b(?=\w*[Ѐ-ӿ])(?=\w*[A-Za-z])\w+\b")


def mixed_script_words(text: str) -> list[str]:
    """Words with Cyrillic and Latin letters in them ("koncepата").  A name with
    a Serbian ending ("Python-у") is two words, so it does not count."""
    return _MIXED_WORD.findall(text)


def code_problems(request: str, inclusive: bool = False) -> list[str]:
    """What code alone can catch.  `inclusive`: the request is about a
    student's difficulty (its recipe has an inclusive part)."""
    problems = []
    if len(serbian_latin_words(request)) >= 2:
        problems.append("not_cyrillic")
    if mixed_script_words(request):
        problems.append("mixed_script")
    if _GRADE.search(request):
        problems.append("grade")
    if inclusive and _OUTCOMES.search(request):
        problems.append("outcomes_in_inclusive")
    return problems


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    words = _words(text)
    if len(words) < k:
        return {tuple(words)}
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def near_duplicates(
    texts: list[str], threshold: float = 0.5, skip: frozenset[int] = frozenset()
) -> dict[int, int]:
    """Index of each text that is a near-duplicate -> the earlier one it repeats.

    Indices in `skip` are neither checked nor compared against: bare requests
    ("План часа за ову лекцију.") are meant to look alike, and the lesson is
    what makes each row different.
    """
    sets = [shingles(t) for t in texts]
    dupes: dict[int, int] = {}
    for i in range(len(texts)):
        if i in skip:
            continue
        for j in range(i):
            if j in skip:
                continue
            if j not in dupes and jaccard(sets[i], sets[j]) >= threshold:
                dupes[i] = j
                break
    return dupes


def opening(text: str, n: int = 2) -> str:
    return " ".join(_words(text)[:n])


def overused_openings(texts: list[str], cap: float = 0.05) -> dict[str, int]:
    """Openings used by more than `cap` of the pool (at least 3 times)."""
    counts = Counter(opening(t) for t in texts)
    limit = max(2, int(cap * len(texts)))
    return {o: c for o, c in counts.most_common() if c > limit}


def check_brief(text: str) -> str:
    """The brief without its Style and Opening lines: they are how it reads,
    not something the request has to carry, and the pilot's checker dropped
    plans for them."""
    return "\n".join(
        line
        for line in text.splitlines()
        if not line.strip().startswith(("Style:", "Opening:"))
    )


def _reason_kind(reason: str) -> str:
    """A drop reason without its details, for counting."""
    for prefix in ("missing", "near-duplicate"):
        if reason.startswith(prefix):
            return prefix
    return reason


# ---------------------------------------------------------------------------
# Draft file for rating
# ---------------------------------------------------------------------------


def _yaml_str(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def write_draft(rows: list[dict], path: Path, header: str) -> None:
    """The same shape as the hand-written rounds: fill `realistic` and `note`."""
    lines = [f"# {line}" if line else "#" for line in header.splitlines()]
    lines.append("")
    for row in rows:
        lines += [
            f"- id: {row['id']}",
            f"  use_case: {row['use_case']}",
            f"  lesson: {row['source']}",
            f"  recipe: {_yaml_str(recipe_summary(row))}",
            "  request: |",
            *[f"    {line}" for line in row["request"].splitlines() or [""]],
            f"  checker: {_yaml_str(row['verdict'])}",
            "  realistic:",
            "  note:",
            "",
        ]
    lines += ["# Missing kinds of request (optional), one per comment line:", "#", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

_questions_opt = click.option(
    "--questions",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_QUESTIONS_FULL,
    show_default=True,
    help="The fine-tuning repo's questions_full.jsonl: one system message "
    "(lecture arc + whole activity) per activity.",
)
_model_opt = click.option(
    "--model", default=None, help=f"Default: {LOCAL_MODEL}, or {TEACHER_MODEL} with --azure."
)
_base_url_opt = click.option("--base-url", default=DEFAULT_VLLM_BASE_URL, show_default=True)
_concurrency_opt = click.option(
    "--concurrency",
    type=int,
    default=None,
    help=f"Default: {LOCAL_CONCURRENCY} local, {AZURE_CONCURRENCY} with --azure.",
)
_azure_opt = click.option(
    "--azure/--local",
    default=False,
    help="Call the teacher model on Azure instead of the local vLLM server.",
)


def _resolve(azure: bool, model: str | None, concurrency: int | None) -> tuple[str, int]:
    if azure:
        return model or TEACHER_MODEL, concurrency or AZURE_CONCURRENCY
    return model or LOCAL_MODEL, concurrency or LOCAL_CONCURRENCY


@click.command("label")
@_questions_opt
@click.option("--course", "courses", multiple=True, help="Only these courses. Repeatable.")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
@_model_opt
@_base_url_opt
@_concurrency_opt
def label(questions, courses, output, model, base_url, concurrency) -> None:
    """Step 1: label which use cases each activity suits (27B, greedy)."""
    model, concurrency = _resolve(False, model, concurrency)
    activities = list(load_activities(questions, courses).values())
    click.echo(f"{len(activities)} activities, {model} @ {base_url} x{concurrency}")
    client = local_client(base_url)
    stats = Stats("label", model)

    def work(a: dict):
        parsed, usage = ask(client, model, a["system_message"], LABEL_PROMPT, ActivityLabel, 0)
        stats.add(usage)
        return parsed

    rows = []
    for a, parsed, error in fan_out(activities, work, concurrency, lambda a: a["source"]):
        if error:
            stats.fail()
            continue
        rows.append(
            {k: a[k] for k in ("source", "course", "activity")}
            | token_estimates(a["system_message"])
            | parsed.model_dump()
        )
    rows.sort(key=lambda r: r["source"])
    write_jsonl(rows, output)
    suits = {uc: sum(r[uc] for r in rows) for uc in USE_CASES}
    stats.finish(output, activities=len(activities), labelled=len(rows), suits=suits)
    click.echo(f"suits: {suits}\nWrote {len(rows)} -> {output}")


@click.command("draw")
@click.option("--labels", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)
@click.option("-n", "n", type=int, required=True, help="How many requests in total.")
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--use-case", "use_cases", type=click.Choice(USE_CASES), multiple=True,
              help="Only these pools, e.g. to try out one pool's recipes. Repeatable.")
@click.option("--min-material-tokens", type=int, default=MIN_MATERIAL_TOKENS,
              show_default=True,
              help="Skip activities with less lesson text than this (a 3-sentence intro).")
@click.option("--max-context-tokens", type=int, default=MAX_CONTEXT_TOKENS,
              show_default=True,
              help="Skip activities whose whole context (lecture arc + activity) is "
              "longer than this.")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def draw(labels, n, seed, use_cases, min_material_tokens, max_context_tokens, output) -> None:
    """Step 2: draw one recipe per request (code, no model)."""
    rows = read_jsonl(labels)
    if rows and "material_tokens" not in rows[0]:
        raise click.ClickException(
            f"{labels} has no token counts: it predates them. Re-run `astd label`."
        )
    eligible = [
        r for r in rows
        if min_material_tokens <= r["material_tokens"]
        and r["context_tokens"] <= max_context_tokens
    ]
    click.echo(
        f"{len(eligible)} of {len(rows)} activities in range "
        f"(lesson text >= {min_material_tokens}, context <= {max_context_tokens} tokens): "
        f"{sum(r['material_tokens'] < min_material_tokens for r in rows)} too short, "
        f"{sum(r['context_tokens'] > max_context_tokens for r in rows)} too long"
    )
    activities = [
        Activity(
            source=r["source"],
            course=r["course"],
            activity=r["activity"],
            suits={uc: r[uc] for uc in USE_CASES},
        )
        for r in eligible
    ]
    recipes, short = draw_recipes(activities, n, seed, tuple(use_cases) or USE_CASES)
    write_jsonl(recipes, output)
    counts = Counter(r["use_case"] for r in recipes)
    click.echo(f"recipes per pool: {dict(counts)}")
    click.echo(f"bare: {sum(r['bare'] for r in recipes)}  "
               f"inclusive: {sum(bool(r['inclusive']) for r in recipes)}  "
               f"combined: {sum(bool(r['also']) for r in recipes)}")
    if short:
        click.echo(f"WARNING: too few suitable activities, short by {short}")
    click.echo(f"Wrote {len(recipes)} -> {output}")


@click.command("write")
@_questions_opt
@click.option("--recipes", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--temperature", type=float, default=0.9, show_default=True)
@_azure_opt
@_model_opt
@_base_url_opt
@_concurrency_opt
def write(questions, recipes, output, temperature, azure, model, base_url, concurrency) -> None:
    """Step 3: write each recipe as a teacher's request (27B, sampled).

    One call per activity with all its recipes, so the model sees what it
    already wrote for that lesson.  `--temperature` applies to the local model
    only: gpt-5.x on Azure runs at its default.
    """
    model, concurrency = _resolve(azure, model, concurrency)
    recipe_rows = read_jsonl(recipes)
    activities = load_activities(questions, {r["course"] for r in recipe_rows})
    by_source: dict[str, list[dict]] = {}
    for r in recipe_rows:
        by_source.setdefault(r["source"], []).append(r)
    jobs = sorted(by_source.items())
    where = "Azure" if azure else base_url
    click.echo(f"{len(recipe_rows)} recipes on {len(jobs)} activities, "
               f"{model} @ {where} x{concurrency}"
               + ("" if azure else f", temperature {temperature}"))
    client = make_client(azure, base_url)
    stats = Stats("write", model)

    def work(job):
        source, group = job
        briefs = "\n\n".join(brief(r, i) for i, r in enumerate(group, 1))
        prompt = WRITE_PROMPT.format(n=len(group), briefs=briefs)
        parsed, usage = ask(client, model, activities[source]["system_message"], prompt,
                            WrittenRequests, temperature, azure)
        stats.add(usage)
        return parsed

    rows, missing = [], 0
    for (source, group), parsed, error in fan_out(jobs, work, concurrency, lambda j: j[0]):
        if error:
            stats.fail()
            missing += len(group)
            continue
        written = {w.brief: w.request.strip() for w in parsed.requests}
        for i, recipe in enumerate(group, 1):
            text = written.get(i)
            if not text:
                missing += 1
                continue
            rows.append({**recipe, "brief": brief(recipe, 1), "request": text,
                         "writer": model})
    rows.sort(key=lambda r: r["id"])
    write_jsonl(rows, output)
    stats.finish(output, recipes=len(recipe_rows), written=len(rows), missing=missing)
    click.echo(f"Wrote {len(rows)} requests ({missing} missing) -> {output}")


@click.command("check")
@_questions_opt
@click.option("--requests", "requests_file",
              type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--draft", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Also write every request, kept or not, to a YAML file for rating.")
@_azure_opt
@_model_opt
@_base_url_opt
@_concurrency_opt
def check(questions, requests_file, output, draft, azure, model, base_url, concurrency) -> None:
    """Step 4: check each request (27B, greedy), then drop near-duplicates.

    `output` holds every request with its verdict and a `keep` flag.  Openings
    over the cap are reported, not dropped: the fix is to regenerate them.
    """
    model, concurrency = _resolve(azure, model, concurrency)
    rows = read_jsonl(requests_file)
    activities = load_activities(questions, {r["course"] for r in rows})
    click.echo(f"{len(rows)} requests, {model} @ {'Azure' if azure else base_url} "
               f"x{concurrency}")
    client = make_client(azure, base_url)
    stats = Stats("check", model)

    def work(row: dict):
        prompt = CHECK_PROMPT.format(brief=check_brief(row["brief"]), request=row["request"])
        parsed, usage = ask(client, model, activities[row["source"]]["system_message"],
                            prompt, RequestCheck, 0, azure)
        stats.add(usage)
        return parsed

    checked = []
    for row, parsed, error in fan_out(rows, work, concurrency, lambda r: r["id"]):
        if error:
            stats.fail()
            verdict = {"check_failed": True}
        else:
            verdict = parsed.model_dump()
        verdict["code_problems"] = code_problems(row["request"], bool(row.get("inclusive")))
        checked.append({**row, "check": verdict})
    checked.sort(key=lambda r: r["id"])

    # Near-duplicates across the whole pool, not only within an activity.
    bare = frozenset(i for i, r in enumerate(checked) if r.get("bare"))
    dupes = near_duplicates([r["request"] for r in checked], skip=bare)
    for i, row in enumerate(checked):
        c = row["check"]
        reasons = []
        if c.get("check_failed"):
            reasons.append("check failed")
        else:
            if not c["asks_for_use_case"]:
                reasons.append("wrong use case")
            if not c["answerable"]:
                reasons.append("not answerable")
            if c["missing_requirements"]:
                reasons.append("missing: " + "; ".join(c["missing_requirements"]))
            reasons += sorted(set(c["problems"]))
        reasons += [f"code: {p}" for p in c["code_problems"]]
        if i in dupes:
            reasons.append(f"near-duplicate of {checked[dupes[i]]['id']}")
        row["keep"] = not reasons
        row["drop_reasons"] = reasons
        row["verdict"] = "keep" if not reasons else "drop: " + " | ".join(reasons)

    write_jsonl(checked, output)
    kept = [r for r in checked if r["keep"]]
    over = overused_openings([r["request"] for r in checked if not r.get("bare")])
    reasons = Counter(
        _reason_kind(reason) for r in checked for reason in r["drop_reasons"]
    )
    stats.finish(output, requests=len(checked), kept=len(kept),
                 drop_reasons=dict(reasons), overused_openings=over)
    click.echo(f"kept {len(kept)} of {len(checked)}")
    click.echo(f"drop reasons: {dict(reasons)}")
    click.echo(f"openings over the cap: {over or 'none'}")
    click.echo("most common openings: "
               f"{Counter(opening(r['request']) for r in checked).most_common(8)}")
    if draft:
        write_draft(
            checked,
            draft,
            f"Teacher requests from code-drawn recipes, written by "
            f"{checked[0].get('writer', LOCAL_MODEL)}, checked by {model}.\n"
            "`checker` is what the check and the code filters said; rate every\n"
            "request anyway, so we learn whether the checker agrees with you.\n"
            "\n"
            "How to rate: fill `realistic` with yes or no, and `note` with a word on why.",
        )
        click.echo(f"Draft for rating -> {draft}")


def export_rows(checked: list[dict], activities: dict[str, dict], run: str) -> dict[str, list[dict]]:
    """Kept requests as questions-file records, grouped by use case.

    One file per use case, because each is judged with its own rubric and
    `gen-answers` keeps only source, context, question and answer.  The
    context is the whole activity with its lecture arc: what the request was
    written against.
    """
    by_use_case: dict[str, list[dict]] = {}
    for r in checked:
        if not r["keep"]:
            continue
        if r["source"] not in activities:
            raise click.ClickException(
                f"{r['source']}: not in the questions file (or a held-out course)"
            )
        by_use_case.setdefault(r["use_case"], []).append(
            {
                "source": r["source"],
                "course": r["course"],
                "activity": r["activity"],
                "use_case": r["use_case"],
                "recipe_id": f"{run}/{r['id']}",
                "bare": r["bare"],
                "inclusive": bool(r["inclusive"]),
                "system_message": activities[r["source"]]["system_message"],
                "questions": [r["request"]],
            }
        )
    for rows in by_use_case.values():
        rows.sort(key=lambda row: row["recipe_id"])
    return by_use_case


@click.command("export")
@_questions_opt
@click.option("--checked", "checked_files", multiple=True, required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="A `check` output. Repeatable: runs on different courses merge here.")
@click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
def export(questions, checked_files, output_dir) -> None:
    """Step 5: kept requests -> questions_<use case>.jsonl for `astft gen-answers`."""
    merged: dict[str, list[dict]] = {}
    for path in checked_files:
        checked = read_jsonl(path)
        activities = load_activities(questions, {r["course"] for r in checked})
        for use_case, rows in export_rows(checked, activities, path.parent.name).items():
            merged.setdefault(use_case, []).extend(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    for use_case in sorted(merged):
        rows = merged[use_case]
        sources = [r["source"] for r in rows]
        if len(sources) != len(set(sources)):
            raise click.ClickException(
                f"{use_case}: an activity appears twice; the merged runs overlap"
            )
        write_jsonl(rows, output_dir / f"questions_{use_case}.jsonl")
        click.echo(
            f"{use_case:<12} {len(rows):>5} requests  "
            f"(bare {sum(r['bare'] for r in rows)}, "
            f"inclusive {sum(r['inclusive'] for r in rows)})"
        )
    click.echo(f"Wrote {sum(map(len, merged.values()))} requests -> {output_dir}")

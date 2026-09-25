"""Unite the content rows and the task rows into one judged file.

The two pools are generated and judged apart and meet only here, right before
`make-sft`.  Each was ranked against its own rubric -- the content rows as one
batch, every use case as its own -- so each got its own repair/rewrite split.
Ranking them together would put scores from different rubrics on one scale,
and whichever rubric is strictest would take nearly all the rewrites.

The output has the judged-file shape (`written.jsonl`) that the fine-tuning
repo's `make-sft` reads, so every row, content or task, is normalised, shaped
and length-capped by the same code on its way into training.  Two fields are
added for reading the set afterwards; `make-sft` ignores them:

    origin    "content" or "task"
    use_case  the use case a task row belongs to

Task rows are spread evenly across use cases; a use case with fewer rows than
its quota hands the rest to the others.  Each use case is put in a fixed order
by the seed and its own name, and its quota is taken from the front -- so a
smaller share draws a subset of a larger one, and two mix points differ only in
how many task rows they carry, never in which.
"""

from __future__ import annotations

import random
from pathlib import Path

import click
from ai_assistant_fine_tuning.core import CHARS_PER_TOKEN
from ai_assistant_fine_tuning.io_jsonl import read_jsonl, write_jsonl

from ai_assistant_task_data.config import HELD_OUT_COURSES, course_of

REQUIRED_FIELDS = ("source", "system_message", "question", "improved_answer", "mode")


def allocate(available: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` rows across use cases as evenly as their sizes allow."""
    alloc = dict.fromkeys(available, 0)
    remaining = min(total, sum(available.values()))
    open_ = sorted(key for key, n in available.items() if n > 0)
    while remaining and open_:
        each, extra = divmod(remaining, len(open_))
        for i, key in enumerate(open_):
            give = min(each + (i < extra), available[key] - alloc[key])
            alloc[key] += give
            remaining -= give
        open_ = [key for key in open_ if alloc[key] < available[key]]
    return alloc


def task_target(n_content: int, share: float) -> int:
    """How many task rows make them `share` of the merged set."""
    return round(share * n_content / (1 - share))


def merge_rows(
    content: list[dict],
    tasks: dict[str, list[dict]],
    share: float,
    seed: int,
) -> tuple[list[dict], int]:
    """Merge the pools.  Returns the rows and how many held-out ones were dropped.

    Content rows from a held-out course are dropped: they were generated before
    the hold-out was decided.  A task row from one raises instead, because it
    means the generator read a course it must never see.
    """
    for use_case, rows in tasks.items():
        leaked = sorted({course_of(r) for r in rows} & HELD_OUT_COURSES)
        if leaked:
            raise ValueError(
                f"use case {use_case!r} has rows from held-out course(s): "
                f"{', '.join(leaked)}. Nothing was written."
            )

    kept = [
        {**r, "origin": "content"}
        for r in content
        if course_of(r) not in HELD_OUT_COURSES
    ]
    quota = allocate(
        {use_case: len(rows) for use_case, rows in tasks.items()},
        task_target(len(kept), share),
    )

    merged = list(kept)
    for use_case in sorted(tasks):
        # Sorted before shuffling, so the draw depends on the rows and the seed,
        # not on the completion order `judge` happened to write them in.
        rows = sorted(tasks[use_case], key=lambda r: (r["source"], r["question"]))
        random.Random(f"{seed}/{use_case}").shuffle(rows)
        merged += [
            {**r, "origin": "task", "use_case": use_case}
            for r in rows[: quota[use_case]]
        ]
    return merged, len(content) - len(kept)


def _check_fields(rows: list[dict], label: str) -> None:
    for i, row in enumerate(rows, 1):
        missing = [f for f in REQUIRED_FIELDS if not str(row.get(f) or "").strip()]
        if missing:
            raise click.ClickException(
                f"{label}, record {i}: missing or blank {', '.join(missing)}"
            )


def _report(merged: list[dict]) -> None:
    """Rows and answer tokens per pool.  A test is several times longer than a
    content answer, so a share by rows can be a much larger share of the loss."""
    groups: dict[str, list[dict]] = {}
    for r in merged:
        key = "content" if r["origin"] == "content" else f"task/{r['use_case']}"
        groups.setdefault(key, []).append(r)

    def tokens(rows: list[dict]) -> float:
        return sum(len(r["improved_answer"]) for r in rows) / CHARS_PER_TOKEN

    all_tok = tokens(merged)
    click.echo(
        f"\n{'pool':<26} {'rows':>6} {'% rows':>7} {'rewrite':>8} "
        f"{'~ans tok':>10} {'% tok':>6}"
    )
    for key in sorted(groups, key=lambda k: (k != "content", k)):
        rows = groups[key]
        rewrites = sum(r["mode"] == "rewrite" for r in rows)
        click.echo(
            f"{key:<26} {len(rows):>6} {len(rows) / len(merged):>7.1%} "
            f"{rewrites / len(rows):>8.0%} {tokens(rows):>10,.0f} "
            f"{tokens(rows) / all_tok:>6.1%}"
        )
    task_rows = [r for r in merged if r["origin"] == "task"]
    if task_rows:
        click.echo(
            f"{'all tasks':<26} {len(task_rows):>6} "
            f"{len(task_rows) / len(merged):>7.1%} {'':>8} "
            f"{tokens(task_rows):>10,.0f} {tokens(task_rows) / all_tok:>6.1%}"
        )
    click.echo(f"(answer tokens estimated at {CHARS_PER_TOKEN} chars per token)")


@click.command("merge")
@click.option(
    "--content",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Judged content file from the fine-tuning repo (written_*.jsonl).",
)
@click.option(
    "--tasks",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    help="Judged task file, one per use case. Repeatable. A row's use case is "
    "its `use_case` field, else the file name.",
)
@click.option(
    "--share",
    type=click.FloatRange(0, 1, max_open=True),
    default=None,
    help="Task rows as a share of the merged set's rows. Required with --tasks.",
)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Merged judged file; feed it to `astft make-sft --written`.",
)
def merge(
    content: Path,
    tasks: tuple[Path, ...],
    share: float | None,
    seed: int,
    output: Path,
) -> None:
    """Merge content rows and task rows into one judged file for make-sft."""
    if tasks and share is None:
        raise click.UsageError("--share is required with --tasks")

    content_rows = read_jsonl(content)
    _check_fields(content_rows, content.name)
    task_rows: dict[str, list[dict]] = {}
    for path in tasks:
        rows = read_jsonl(path)
        _check_fields(rows, path.name)
        for r in rows:
            task_rows.setdefault(r.get("use_case") or path.stem, []).append(r)

    try:
        merged, dropped = merge_rows(content_rows, task_rows, share or 0.0, seed)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    n_content = len(content_rows) - dropped
    wanted = task_target(n_content, share or 0.0)
    got = len(merged) - n_content
    if got < wanted:
        click.echo(
            f"WARNING: asked for {wanted} task rows, only {got} exist. "
            f"The task share is {got / len(merged):.1%}, not {share:.1%}."
        )

    write_jsonl(merged, output)
    click.echo(
        f"Dropped {dropped} content rows from held-out courses "
        f"({', '.join(sorted(HELD_OUT_COURSES))})"
    )
    _report(merged)
    click.echo(f"\nWrote {len(merged)} rows -> {output}")
    click.echo("Next: astft make-sft --written <this file> (in the fine-tuning repo)")

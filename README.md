# AI-Assistant-Task-Data

Teacher-task rows for the training set of the Serbian teaching assistant built
in [AI-Assistant-Fine-Tuning](https://github.com/Petlja/AI-Assistant-Fine-Tuning).

That repo's pipeline builds **content rows**. It writes one question per lesson
segment, the base model (`Qwen/Qwen3-14B`) answers it, and the teacher model
scores the answer, then repairs or rewrites it. Those rows teach the model to
explain what a lesson says. They don't teach it to do what teachers actually
ask for: write a test, set homework, comment on a student's code, summarise a
lesson for a substitute.

This repo builds **task rows** for those requests, grounded in the same
lessons. They are added to the content rows as a minority share, to move the
model toward teacher tasks without losing what the content rows give it.

## How it fits together

```
AI-Assistant-Fine-Tuning                 AI-Assistant-Task-Data (this repo)
------------------------                 ----------------------------------
gen-questions -> gen-answers -> judge    requests -> gen-answers -> judge
        |                                         (one file per use case)
        v                                                 |
written_*.jsonl (content rows)                            v
        |                                written_<use case>.jsonl
        +--------------------+   +-----------------------+
                             v   v
                          astd merge          <- the two pools meet only here
                              |
                              v
                astft make-sft -> sft-finetune (fine-tuning repo)
```

- **Code is reused, not copied.** This repo imports the fine-tuning repo's
  modules (`io_jsonl`, `judging`, `core`) straight from its checkout, and runs
  its `gen-answers`, `judge` and `make-sft` commands. See
  [fine_tuning.py](src/ai_assistant_task_data/fine_tuning.py) for why that
  repo can't be a normal dependency.
- **Every file is in the fine-tuning repo's formats.** Requests use the
  questions-file shape, so `astft gen-answers` reads them unchanged. Judged task
  rows use the `written.jsonl` shape, so `make-sft` builds training rows from
  them with the same code as the content rows.
- **Each pool is judged and ranked on its own.** The content rows are one batch
  and each use case is another, each with its own rubric. Scores from different
  rubrics are not on one scale, so a single ranking would give nearly all the
  rewrites to the strictest rubric. Each pool rewrites its bottom **20%** by
  substance score and repairs the rest.

## Rules

- **Held-out courses never enter training.** Nothing is generated from
  `os6_inf_prog` or `gim1_rac_ikt`, because the use-case test runs on them.
  `astd merge` drops content rows from them and refuses any task row from them.
- **Test cases are never used** as examples, few-shot prompts or templates for
  requests.
- **No fixed template per use case.** Vary who is asking, length, constraints
  and script, so the model learns the task rather than one way of phrasing it.
- **The teacher model is `gpt-5.4`**, for requests, judging and writing.

## Setup

The repos sit side by side:

```
<parent>/AI-Assistant-Fine-Tuning
<parent>/AI-Assistant-Task-Data
<parent>/PLCT-AI-Data-Unifier       # course dataset, and a dependency
```

If the fine-tuning repo is elsewhere, set `AI_ASSISTANT_FINE_TUNING_PATH`.

```bash
uv sync
uv run pytest
```

Azure calls need `CHATAI_AZURE_API_KEY`, as in the fine-tuning repo.

## Commands

### `astd merge`

Merges the content rows and the task rows into one judged file for `make-sft`.

```bash
uv run astd merge \
  --content ../AI-Assistant-Fine-Tuning/finetune-data-sept/td/written_derived.jsonl \
  --tasks data/judged/written_tests.jsonl --tasks data/judged/written_homework.jsonl \
  --share 0.10 -o data/merged/written_mix10.jsonl
```

- `--share` is the task rows' share of the merged set, by rows. The report
  also shows each pool's share of **answer tokens**, because a test is several
  times longer than a content answer.
- Task rows are spread evenly across use cases. A smaller share draws a subset
  of a larger one with the same seed, so two mix points differ only in how
  many task rows they carry.
- Without `--tasks`, it writes the content rows minus the held-out courses.

Then, in the fine-tuning repo:

```bash
astft make-sft --written ../AI-Assistant-Task-Data/data/merged/written_mix10.jsonl \
  -o finetune-data-sept/td/sft_mix10.jsonl --rows all --shape prompt-completion
```

## Not built yet

- The request generator (lesson → teacher requests, per use case).
- Per-use-case rubrics for `judge`.

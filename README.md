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
  rewrites to the strictest rubric.
- **Each pool sets its own rewrite share.** A repair keeps the base model's own
  answer and fixes it. A rewrite replaces it with the teacher's, written from
  the material. The point of the split is to keep no weak answer, so the share
  is wherever a pool's weak answers stop, not a common number. The content rows
  use 0.25. For a use case, score it first (`--scores-only`), look at the
  scores, and then set `--rewrite-share` to match. The share is applied after
  scoring, so choosing it costs nothing.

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

### Teacher requests: `astd label`, `draw`, `write`, `check`

Requests are built in five steps, each writing a file the next one reads, and a
`<output>.stats.json` with calls, failures, wall time and tokens.

```bash
R=data/requests/<run>

# 1. which use cases each activity suits, and its estimated token counts
#    (local model on vLLM, greedy)
uv run astd label --course <course> --course <course> -o $R/labels.jsonl

# 2. one recipe per request, drawn in code: use case, requirements, style,
#    opening, inclusive add-on.  One request per activity per use case.
uv run astd draw --labels $R/labels.jsonl -n 40 --seed 0 -o $R/recipes.jsonl
#    (--use-case lesson_plan: only that pool, to try out its recipes)
#    Activities outside --min-material-tokens (1000) / --max-context-tokens
#    (8000) are skipped; `label` records both counts.

# 3. each recipe put into a teacher's words (teacher model on Azure)
uv run astd write --azure --recipes $R/recipes.jsonl -o $R/requests.jsonl

# 4. check each request against its recipe and the style rules (local model),
#    plus code checks and near-duplicates; --draft writes a YAML file for rating
uv run astd check --requests $R/requests.jsonl -o $R/checked.jsonl \
  --draft data/drafts/requests-draft-NN.yaml

# 5. kept requests -> data/questions/<run>/questions_<use case>.jsonl, the
#    input of `astft gen-answers`.  Repeat --checked to merge runs.
uv run astd export --checked $R/checked.jsonl --output-dir data/questions/<run>
```

- **Activities and their context** come from the fine-tuning repo's
  `questions_full.jsonl` (`--questions`): the lecture arc plus the whole
  activity, the context the request is later answered from. Held-out courses
  are skipped, and asking for one is an error.
- **Recipes are English and say what the teacher wants, never how.** The
  writer gets style rules and no example requests, so it has no wording to
  copy. The recipe stays beside the request for counting coverage; the
  answering model and the judge see only the request.
- **The local steps need the vLLM server** at `--base-url` (default
  `http://localhost:8000/v1`) serving `Qwen/Qwen3.8-27B-FP8`. `--azure` sends a
  step to the teacher model instead (`gpt-5.4`, needs `CHATAI_AZURE_API_KEY`).
- `check` keeps a request only if the model and the code checks find nothing.
  It reports openings used by more than 5% of the requests, but does not
  regenerate them yet.

### Judging a use case

Each use case has its own rubric: a TOML file for `astft judge --prompts`. The
fine-tuning repo's AGENTS.md describes the format. `judge` runs from the
fine-tuning repo's environment:

```bash
FT=../AI-Assistant-Fine-Tuning/.venv-gentd313/Scripts/python.exe

# 1. score only, then look at where the weak answers are
$FT -m ai_assistant_fine_tuning.cli judge --prompts rubrics/tests.toml --model gpt-5.4 \
  --answers data/answers/answers_tests.jsonl \
  --scores-output data/judged/scores_tests.jsonl \
  --written-output data/judged/written_tests.jsonl --scores-only

# 2. write, at the share chosen from those scores
$FT -m ai_assistant_fine_tuning.cli judge --prompts rubrics/tests.toml --model gpt-5.4 \
  --answers data/answers/answers_tests.jsonl \
  --scores-output data/judged/scores_tests.jsonl \
  --written-output data/judged/written_tests.jsonl --write split --rewrite-share 0.40
```

Every scored row records the judge's name. `--resume` refuses files scored by
a different judge, so one rubric's files can't be continued with another's.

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

- Regenerating requests whose opening is over-used (`check` only reports them).
- The rubric files, `rubrics/<use case>.toml`.

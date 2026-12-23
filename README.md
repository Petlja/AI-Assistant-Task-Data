# AI-Assistant-Task-Data

Generates teacher-task training rows (tests, homework, lesson plans, examples,
adapted material) from course lessons, and merges them with the content rows
from [AI-Assistant-Fine-Tuning](https://github.com/Petlja/AI-Assistant-Fine-Tuning)
into one judged file for `astft make-sft`.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. Clone the repos side
by side:

```
<parent>/AI-Assistant-Fine-Tuning
<parent>/AI-Assistant-Task-Data
<parent>/PLCT-AI-Data-Unifier
```

This repo imports modules from the AI-Assistant-Fine-Tuning checkout instead of
installing it as a package. Set `AI_ASSISTANT_FINE_TUNING_PATH` if that repo is
somewhere else.

```bash
uv sync
uv run pytest
```

| Variable | Used for |
|---|---|
| `CHATAI_AZURE_API_KEY` | Teacher model on Azure (`--azure`). If unset, the OpenAI API is used with `OPENAI_API_KEY`. |
| `CHATAI_AZURE_ENDPOINT` | Azure endpoint override |
| `AI_ASSISTANT_FINE_TUNING_PATH` | Location of the fine-tuning repo, if it is not a sibling |

Without `--azure`, the model steps call an OpenAI-compatible server (vLLM) at
`--base-url`, serving `Qwen/Qwen3.8-27B-FP8`.

## Commands

The CLI is `astd`. Use cases: `test`, `homework`, `lesson_plan`, `example`,
`adaptation`.

Requests are built in five steps, each reading the previous step's output.
`label`, `write` and `check` also write `<output>.stats.json` with calls,
failures, wall time and tokens.

Every step that takes `--questions` reads the fine-tuning repo's
`questions_full.jsonl` (default:
`../AI-Assistant-Fine-Tuning/finetunedata/questions/questions_full.jsonl`),
which holds one system message (lecture arc plus the whole activity) per
activity.

### `astd label`

Labels which use cases each activity suits and records its token counts. Runs
greedy on the local model. Held-out courses (`os6_inf_prog`, `gim1_rac_ikt`)
are skipped, and requesting one with `--course` is an error.

| Option | Default | Description |
|---|---|---|
| `--questions` | see above | Fine-tuning repo's `questions_full.jsonl` |
| `--course` | all | Only these courses. Repeatable. |
| `-o, --output` | required | Labels file |
| `--model` | `Qwen/Qwen3.8-27B-FP8` | Model name |
| `--base-url` | `http://localhost:8000/v1` | Local server |
| `--concurrency` | `16` | Parallel requests |

### `astd draw`

Draws one recipe per request in code, with no model call: use case,
requirements, style and opening. Activities outside the token limits are
skipped.

| Option | Default | Description |
|---|---|---|
| `--labels` | required | `label` output |
| `-n` | required | Total number of requests |
| `--seed` | `0` | Random seed |
| `--use-case` | all | Only these use cases. Repeatable. |
| `--min-material-tokens` | `1000` | Skip activities with less lesson text than this |
| `--max-context-tokens` | `8000` | Skip activities whose whole context is longer than this |
| `-o, --output` | required | Recipes file |

### `astd write`

Writes each recipe as a teacher's request. Makes one call per activity with all
its recipes.

| Option | Default | Description |
|---|---|---|
| `--questions` | see above | Fine-tuning repo's `questions_full.jsonl` |
| `--recipes` | required | `draw` output |
| `-o, --output` | required | Requests file |
| `--temperature` | `0.9` | Local model only |
| `--azure / --local` | `--local` | Teacher model on Azure, or the local server |
| `--model` | `Qwen/Qwen3.8-27B-FP8`, or `gpt-5.4` with `--azure` | Model name |
| `--base-url` | `http://localhost:8000/v1` | Local server |
| `--concurrency` | `16` local, `4` with `--azure` | Parallel requests |

### `astd check`

Checks each request against its recipe and the style rules (greedy), runs code
checks, and drops near-duplicates. The output holds every request with its
verdict and a `keep` flag. Openings used by more than 5% of requests are
reported, not dropped.

| Option | Default | Description |
|---|---|---|
| `--questions` | see above | Fine-tuning repo's `questions_full.jsonl` |
| `--requests` | required | `write` output |
| `-o, --output` | required | Checked file |
| `--draft` | none | Also write every request to a YAML file for rating |
| `--azure / --local` | `--local` | Teacher model on Azure, or the local server |
| `--model` | `Qwen/Qwen3.8-27B-FP8`, or `gpt-5.4` with `--azure` | Model name |
| `--base-url` | `http://localhost:8000/v1` | Local server |
| `--concurrency` | `16` local, `4` with `--azure` | Parallel requests |

### `astd export`

Writes the kept requests to `<output-dir>/questions_<use case>.jsonl`, in the
questions format that `astft gen-answers` reads.

| Option | Default | Description |
|---|---|---|
| `--questions` | see above | Fine-tuning repo's `questions_full.jsonl` |
| `--checked` | required | `check` output. Repeatable, to combine runs. |
| `--output-dir` | required | Output directory |

### `astd merge`

Merges judged content rows and judged task rows into one judged file for
`astft make-sft --written`. Content rows from held-out courses are dropped, and
a task row from one is an error. Task rows are spread evenly across use cases.
The report shows each pool's share of rows and of answer tokens. Without
`--tasks`, it writes the content rows minus the held-out courses.

| Option | Default | Description |
|---|---|---|
| `--content` | required | Judged content file from the fine-tuning repo (`written_*.jsonl`) |
| `--tasks` | none | Judged task file, one per use case. Repeatable. |
| `--share` | required with `--tasks` | Task rows as a share of the merged rows, `0 <= x < 1` |
| `--seed` | `0` | Random seed |
| `-o, --output` | required | Merged judged file |

## Rubrics

`rubrics/<use case>.toml` holds the judge prompts for each use case, passed to
`astft judge --prompts`. Each file sets `name`, `system_judge`,
`system_write`, `score_prompt`, `repair_prompt` and `rewrite_prompt`.

## Example run

`gen-answers`, `judge` and `make-sft` are commands of the fine-tuning repo
(`astft`). Run them in that repo's environment.

```bash
R=data/requests/run1

uv run astd label --course os1_dig_svet -o $R/labels.jsonl
uv run astd draw --labels $R/labels.jsonl -n 40 --seed 0 -o $R/recipes.jsonl
uv run astd write --azure --recipes $R/recipes.jsonl -o $R/requests.jsonl
uv run astd check --requests $R/requests.jsonl -o $R/checked.jsonl --draft $R/draft.yaml
uv run astd export --checked $R/checked.jsonl --output-dir data/questions/run1

astft gen-answers --questions data/questions/run1/questions_test.jsonl \
  -o data/answers/answers_test.jsonl

astft judge --prompts rubrics/test.toml --model gpt-5.4 \
  --answers data/answers/answers_test.jsonl \
  --scores-output data/judged/scores_test.jsonl \
  --written-output data/judged/written_test.jsonl \
  --write split --rewrite-share 0.40

uv run astd merge \
  --content ../AI-Assistant-Fine-Tuning/finetunedata/td/written_derived.jsonl \
  --tasks data/judged/written_test.jsonl \
  --tasks data/judged/written_homework.jsonl \
  --share 0.10 -o data/merged/written_mix10.jsonl

astft make-sft --written data/merged/written_mix10.jsonl \
  -o data/merged/sft_mix10.jsonl --rows all --shape prompt-completion
```

`data/` is not tracked by Git.

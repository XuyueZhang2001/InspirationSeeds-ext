# generate_abstract_scenes.py

Purely abstract source images in the style of the Inspiration Seeds paper's vague-prompt strategy (Type 3):
a language model writes short, vague ideas from a minimal instruction, expands each idea into three different
concrete stylistic interpretations, and Qwen-Image renders one image per interpretation.

**300 ideas × 3 interpretations = 900 images.** There is no concept list: the images are decomposed later by the
SAE pipeline, like the paper's images.

---

## Quick start

```bash
# try it: 5 ideas, their prompts, a 3-image benchmark and the time estimate
python generate_abstract_scenes.py --ideas 5 --dry-run

# the full set: 300 ideas -> 900 images on 4 GPUs
python generate_abstract_scenes.py --ideas 300 --gpus 0,1,2,3
```

The dry run saves its ideas, prompts and benchmark images; the full run reuses them.

## Requirements

- **Writer:** `Qwen/Qwen3-VL-8B-Instruct` (text only), loaded with `transformers`.
- **Image generator:** Qwen-Image-2.1-Turbo by default (`QwenImage21Pipeline`): needs `transformers >= 5.17` and
  Diffusers installed from GitHub source (`pip install git+https://github.com/huggingface/diffusers`).
- **GPU:** Qwen-Image-2.1 (7B generator + its text encoder) fits an A100 in bf16. Qwen-Image-2512 (20B) needs about
  60 GB, or `--offload`. The writer and the generator are never loaded at the same time.

---

## Pipeline

Each stage saves its result, and a rerun reuses what is already done.

### Stage 0: ideas

The writer gets only this instruction, with no examples, at temperature 1.0:

```
Write 25 short, vague ideas for images, 3 to 8 words each.
Answer with a JSON list of strings only.
```

Every candidate of 2–10 words is checked against the ideas already accepted **in this output folder**: earlier
calls, earlier runs into the same `--out`, and earlier candidates of the same answer. Nothing else is compared
(no seed files, no other runs).

| Check | Rule | Example (accepted: "a new beginning") |
|---|---|---|
| **Exact** | same words, ignoring case and punctuation | "A New Beginning!" → rejected |
| **Near** | content words overlap ≥ `--idea-max-overlap` (0.5) | "the first new beginning" → rejected |

For the near check, each idea is reduced to its **content words**: small words ("a", "the", "of", …) and words
of 2 letters or fewer are dropped, then one simple ending (-ing, -ed, -ly, -s) and a final e are cut
("beginning" → `beginn`). The overlap is the **Jaccard index**: shared words ÷ all distinct words of both ideas.

```
"the first new beginning"  -> {first, new, beginn}
"a new beginning"          -> {new, beginn}
shared {new, beginn} = 2, all {first, new, beginn} = 3  ->  2/3 = 0.67 >= 0.5  ->  rejected
```

Known limits:
- Synonyms pass: "a fresh start" is not a repeat of "a new beginning".
- Only one ending is cut: "new beginnings" becomes {new, beginning}, overlap 1/3, so it is accepted.

After more than `--max-duplicates` (300) rejected candidates, the stage prints every rejected idea next to the idea
it repeats and stops. The ideas accepted so far are saved; rerunning the same command continues from them.

→ `ideas.jsonl`

### Stage 1: three stylistic interpretations per idea

One writer call per idea (temperature 0.9):

```
Here is a vague concept for an image: "{idea}".
Give 3 different concrete stylistic interpretations of it. Write each as a longer, more specific prompt for a
text-to-image model, 150 to 220 words.
Each prompt:
- shows every element once: no rows, grids, crowds or many copies of the same thing, or reptition of one element;
  and the 3 interpretations share no main element,
- has no text in the image: no letters, words, numbers, signs or labels,
- is detailed and positive: describe what is in the image (forms, materials, colors, light, composition)
- avoid distortion, blur, low quality, or any negative wording.

Answer with a JSON list of 3 strings only.
```

The answer must hold 3 prompts of at least 80% of `--min-words`. Otherwise the writer is asked again, up to 3
attempts, and the best attempt is kept. Prompts that are still short are marked `"short": true`. An idea with no
usable answer gets one row with an empty prompt and `"failed": true`: it is not rendered, and
`--rewrite-prompts` writes it again.

→ `prompts.jsonl`, one row per image: `a_0001_1`, `a_0001_2`, `a_0001_3`

### Stage 2: rendering

One image per interpretation at `--size` (1024 px). Qwen-Image-2.1-Turbo runs its own 8-step schedule at CFG 1,
so no negative prompt is used.

→ `sources/a_0001_1.jpeg`, and review pages `_review/scenes_XX.jpeg`: one row per idea, with its interpretations
side by side and the start of each prompt.

---

## Output folder

```
output/abstract/v1/
  ideas.jsonl              {"id": "a_0001", "idea": "..."}
  prompts.jsonl            one row per image (fields below)
  sources/a_0001_1.jpeg    the images
  _review/scenes_00.jpeg   review pages
  _work/                   renderer.json, todo_write.json, prompts_<gpu>.jsonl (during a run)
```

`prompts.jsonl` fields:

| Field | Meaning |
|---|---|
| `id` | image id, `a_0001_1` (idea 1, interpretation 1) |
| `idea_id`, `idea` | the idea it was expanded from |
| `interpretation` | 1–3 |
| `prompt` | the text-to-image prompt |
| `words`, `short` | word count; `true` if below 80% of `--min-words` |
| `key` | what the prompt depends on (used to decide reuse) |
| `writer` | e.g. `llm:Qwen/Qwen3-VL-8B-Instruct:v3` |
| `generator`, `model` | the image generator |
| `failed` | only on the empty row of an idea that got no usable answer |

**The 3 interpretations of an idea are siblings: keep them in the same train/validation split.**

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `--out` | `output/abstract/v1` | output folder |
| `--ideas` | 300 | number of ideas (images = ideas × interpretations) |
| `--interpretations` | 3 | interpretations (images) per idea |
| `--seed` | 0 | seed of writing and rendering |
| `--dry-run` | off | stages 0–1, the first idea's interpretations, 3-image benchmark and estimate |
| `--no-benchmark` | off | dry run without the benchmark |
| `--rewrite-ideas` | off | write the ideas again (`ideas.jsonl` is replaced) |
| `--rewrite-prompts` | off | write all prompts again |
| `--writer-model` | `Qwen/Qwen3-VL-8B-Instruct` | language model |
| `--idea-batch` | 25 | ideas asked for per call |
| `--idea-max-overlap` | 0.5 | near-check threshold (Jaccard, 0–1) |
| `--max-duplicates` | 300 | stage 0 stops after more rejected candidates |
| `--min-words`, `--max-words` | 150, 220 | length of each interpretation |
| `--gpus` | `0` | GPU ids, one worker per GPU, e.g. `0,1,2,3` |
| `--generator` | `qwen-2.1-turbo` | `qwen-2.1-turbo` (8 steps, CFG 1), `qwen-2.1` (40 steps), `qwen-2512` (50 steps, CFG 4) |
| `--steps`, `--cfg`, `--model` | generator's own | overrides |
| `--offload` | off | CPU offload (Qwen-Image-2512 on a 40 GB GPU) |
| `--size` | 1024 | image size |
| `--rows` | 6 | ideas per review page |

---

## Multiple GPUs

Stage 0 runs in the main process on the first GPU, because the repeat check needs all ideas. Stages 1 and 2 are
split over one worker process per GPU (the same script with an internal `--worker` flag); each shows its own
progress bar. Finished work is kept: after a failure, rerun the same command.

## Reproducibility and reuse

- **Seeds** (all derived from `--seed`):
  - ideas: `seed × 100,000 + accepted ideas × 100 + call number`
  - expansion: `seed × 1,000,000 + idea number × 10 + attempt`
  - images: `seed × 1,000,000 + idea number × 10 + interpretation`
- **Prompt reuse:** saved prompts are reused only if their key matches: the idea, `WRITER_VERSION` (3), the writer
  model, `--interpretations`, `--min-words` and `--max-words`. Raise `WRITER_VERSION` when `EXPAND_PROMPT`
  changes, so old prompts are rewritten instead of reused.
- **Images** are skipped if the file already exists.
- **One generator per folder:** `_work/renderer.json` records it, and a run with another generator is refused
  (use another `--out`).

## Time

Each idea takes one writer call (stage 1) and 3 renders; stage 0 adds one call per 25 ideas plus rejected repeats.
The dry run prints the measured expansion time and seconds per image, and the estimate for the full run:

```
rendering time ≈ images × seconds per image / GPUs
```

## Notes and limits

- **The writer can still break the constraints** (a repeated element, a sign with text, a shared element between
  interpretations). Check the review pages.
- **Stage 0 can end with fewer ideas than asked** when the duplicate stop triggers; the run then continues with the
  ideas it has. Rerun to top up.
- **No negative prompt:** with Turbo (CFG 1) a negative prompt has no effect, so the wording rules in the
  expansion instruction are the only control.
- **License:** Qwen-Image-2.1(-Turbo) is under the Qwen Research License (research and evaluation; a released model
  trained on its images must say "Built with Qwen"). Qwen-Image-2512 is Apache 2.0.
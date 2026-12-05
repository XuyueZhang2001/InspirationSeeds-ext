# Type 4 source images: `generate_targets.py`, `generate_elements.py`, `concepts_common.py`

Type 4 images combine **abstract conceptual guidance** with **known concepts**: a vague idea ("a goodbye on repeat")
steers how an object, an inspiration and a few sampled attributes are fused into one image. Every concept of
every image is known by construction, and each gets its own reference image, so the training inputs are rendered
from the known concepts instead of being estimated by the SAE.

The work is split in two:

| Script | Makes | Writer calls | Renders |
|---|---|---|---|
| `generate_targets.py` | the **target** images (the combinations) | 1 per target: the expanded prompt | targets, 1024 px |
| `generate_elements.py` | the **inputs** of all or selected targets | 1 per target: the element prompts | one image per concept, 768 px |
| `concepts_common.py` | shared code imported by both | – | – |

Together they produce the same output folder structure as `generate_concept_sets_v4.py`, so `score_sweep.py` and
`build_dataset.py` read it unchanged.

---

## Files

Put these in one folder:

```
concepts_common.py
generate_targets.py
generate_elements.py
ideas_10kinds.json        the 300 curated ideas
concept_vocab_v4c.json    the concept vocabulary (v4b is the default; pass v4c for new runs)
```

Requirements: `Qwen/Qwen3-VL-8B-Instruct` as the writer (`transformers`), Qwen-Image-2.1-Turbo as the generator
(`transformers >= 5.17`, Diffusers from GitHub source). The writer and the generator are never loaded together.

## Quick start

```bash
# targets: 3 attributes, dry run first (10 prompts, 3-image benchmark, time estimate)
python generate_targets.py --vocab concept_vocab_v4c.json --out output/concepts/targets_a3 --targets 10 --dry-run
python generate_targets.py --vocab concept_vocab_v4c.json --out output/concepts/targets_a3 --gpus 0,1,2,3

# targets: 5 attributes, in its own folder (and its own seed, if mixed with a3 later)
python generate_targets.py --vocab concept_vocab_v4c.json --attributes 5 --seed 2 \
    --out output/concepts/targets_a5 --targets 10 --dry-run

# inputs: for every target, or only the ones kept after checking the targets
python generate_elements.py --out output/concepts/targets_a3 --all --dry-run
python generate_elements.py --out output/concepts/targets_a3 --all --gpus 0,1,2,3
python generate_elements.py --out output/concepts/targets_a3 --ids-file keep.txt --gpus 0,1,2,3
```

---

## The ideas (`ideas_10kinds.json`)

300 hand-written, checked ideas: **10 kinds × 30**. An idea is short (2–8 words), vague and names no object; it has
**no input image**. It is invisible guidance: it decides *how* the concepts are combined (repetition, erosion,
rhythm, enchantment …), not *what* is in the image.

| Kind | Example ideas |
|---|---|
| transformation | "blossoming in reverse", "shedding a name that no longer fits" |
| cycle | "a goodbye on repeat", "again, but for the first time" |
| impossible world or dream | "a kingdom ruled by questions", "the other side of sleep" |
| mood or moment | "the awe of being small", "the thrill of not knowing" |
| landscape | "distance swallowing every edge", "everything sealed beneath clear ice" |
| expression | "the world caught halfway to its blueprint", "the whole scene in telescopic view" |
| dance | "two elements intertwining without touching", "a handspring frozen in three stages" |
| scientific principle | "surface tension holding the impossible", "convection rising in slow loops" |
| positive magic | "flowers blooming out of thin air", "sparks circling slowly overhead" |
| music | "a melody climbing and falling", "an octave jump into brightness" |

The ideas were checked so that:
1. no two ideas repeat or nearly repeat each other (content-word overlap < 0.5),
2. each kind keeps its own theme words (rhythm belongs to dance and music, gravity to science, …),
3. no idea names a concept the sampler can add (an object, an inspiration, a geometry, a lighting effect, a color,
   a material or an environment), so an idea never adds or duplicates a concept outside the recipe,
4. no idea names a physical object (magic and expression are written as effects: "a spell's trail of light", not
   a wand).

`generate_targets.py` uses the ideas directly (no language model): they are numbered `s_001` … `s_300`, taking the
kinds in turn, and each is used `--uses` times (6) with a different concept set: **300 × 6 = 1800 targets**.

## The concepts (`concept_vocab_v4*.json`)

Each target has an **object** and an **inspiration** (always), plus `--attributes` **a** attributes from the five
sampled categories. Every category owns one visual property, so no two categories describe the same thing:

| Category | Owns | v4 | v4b | **v4c** | Groups (10 values each; color 20 + 20) |
|---|---|---|---|---|---|
| object | what the thing is | 110 | 130 | **130** | garments, furniture, architecture, vehicles, kitchenware, tech, food, everyday items, jewelry, sculptures, origami, *musical instruments*, *sports accessories* |
| inspiration | borrowed structure and character | 100 | 100 | **150** | bioluminescence, corals, gemstones, sea waves, mountains, forest patterns, flowers, ancient history, cell structures, atomic structures, *animal surfaces*, *cosmic*, *fruit and seed sections*, *craft structures*, *modern architecture* |
| geometry | form | 40 | 40 | **40** | basic forms, borrowed silhouettes, structures, design styles |
| lighting | optical effect on or around the object | 40 | 40 | **50** | reflection, refraction and dispersion, shadow, natural optical phenomena, *artificial light* |
| color | hue, palette or painting medium | 40 | 40 | **40** | single colors, palettes and media |
| material | substance and surface pattern | 40 | 40 | **40** | fabrics, natural materials, metals and others, patterns |
| environment | background, weather, sky and time, photographic effects | 40 | 40 | **40** | weather, sky and time, photographic effects, backdrops |

*Italic* groups were added in v4b (objects) and v4c (inspirations, artificial light). `concept_vocab_v4.json`
and `concept_vocab_v4b.json` stay unchanged for the earlier runs.

Every value except the objects has a **definition**: the visual signature it gives the image, e.g.
`a jellyfish = "a translucent bell with long trailing threads and a soft inner glow"`. The writer sees name and
definition and turns them into prose.

**Idea, inspiration and geometry**, for the target "teapot + jellyfish + spiral" with the idea "a goodbye on repeat":

| | Idea | Inspiration | Geometry |
|---|---|---|---|
| What it is | an abstract happening or mood | a real-world source | a pure form |
| Input image | none | a photo of a jellyfish | a plain thing with a spiral form |
| Gives the target | *how* it is combined: repetition, fading | *what* is borrowed: bell, trailing threads, glow | the outline |

---

## `generate_targets.py`: the targets

### Step 0: the idea pool
The 300 ideas are numbered (kinds in turn) and repeated use by use: all ideas once, then all again, …, so any first
part of the list covers all kinds evenly. → `ideas.jsonl`, one row per plan (`id`, `idea`, `kind`,
`seed_idea_id`, `use`).

### Step 1: balanced sampling
Per plan: an object, an inspiration, then **a** attributes from different categories. Each choice takes the
**least used option so far**; among equally used options:
1. objects and inspirations this idea has not had yet come first (its 6 targets meet different ones),
2. then object + inspiration pairs not used before,
3. then `--seed` breaks the tie at random.

All plans are sampled even when `--targets` limits a run, so a part is always the same part of the full design.
Balance at 1800 targets (each count is per value):

| | a = 3, v4c | a = 5, v4c | a = 3, v4b |
|---|---|---|---|
| objects | 13–14 | 13–14 | 13–14 |
| inspirations | 12 | 12 | 18 |
| each attribute category | in 1080 targets | in all 1800 | in 1080 |
| geometry, color, material, environment values | 27 | 45 | 27 |
| lighting values | 21–22 | 36 | 27 |
| targets per idea kind | 180 | 180 | 180 |

→ `_work/plans.jsonl`, `_review/balance.json` (also counts repeated pairs and repeats within an idea).

### Step 2: the expanded prompt
One writer call per plan (temperature 0.8, 2 attempts, a template from the definitions as fallback). The writer
gets the idea and the concepts (`category: name = "definition"`; the object by name only) and these rules:

- every concept gets its own sentence and must be clearly visible; it changes the object (form, surface,
  construction or surroundings) instead of being stuck on top ("never covered with, printed with, decorated with"),
- the inspiration and any reference object are never named, only described,
- nothing that is not asked (no extra objects, colors, lights or styles),
- **background:** an environment attribute sets the background; without one, *a plain neutral background in soft,
  even light*,
- a color attribute decides the hues; a natural optical phenomenon brings its own sky,
- one sentence on composition and viewpoint (angle and framing only), without camera or lens effects unless a
  concept asks for them,
- **ending:** "high detail, sharp focus, photorealistic", or "high detail, sharp focus" when the color is a painting
  medium (watercolor, oil paint, gouache, ink wash, cyanotype).

| Attributes | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Words | 100–130 | 120–150 | 150–180 | 170–200 | 200–230 | 220–260 |

→ `_work/prompts.jsonl` (element prompts left empty)

### Step 3: recipes
One recipe per plan, `r_0001_a3` (`_a` = number of attributes), with v4's fields plus `kind`, `seed_idea_id`,
`use`, `attributes`, `n_inputs`, and per element its `group` and `definition`. → `recipes.jsonl`

### Step 4: rendering
One target per recipe at `--target-size` (1024). → `sources/r_0001_a3.jpeg`, review pages
`_review/targets_XX.jpeg` (target, idea, kind, concepts, start of the prompt).

---

## `generate_elements.py`: the inputs

### Step 0: selection
`--all`, `--ids r_0001_a3,r_0002` (recipe or plan ids) or `--ids-file keep.txt` (one id per line). Unknown ids are
reported; targets not rendered yet are reported but still get their inputs.

### Step 1: element prompts
One writer call per selected recipe (temperature 0.7, 2 attempts), 40–70 words per concept. Each reference image
shows its concept and nothing else of the list:

| Concept | Its reference image |
|---|---|
| object | the plain object alone, neutral material, no pattern, neutral background |
| inspiration | the phenomenon itself, in its natural setting |
| geometry | a *different* plain thing whose form shows the geometry |
| lighting | a simple scene with plain objects in which the effect is obvious |
| color | a scene dominated by the color; for a painting medium, a still life in that medium |
| material | a close-up of the material or pattern |
| environment | the setting itself, empty |

The inputs match the target in **concept, not appearance**: "concentric rings" is the shape of the teapot in the
target, but a target board in its input. That is intended (inputs that showed the answer would make the task
trivial).

**Variation hints:** each value appears many times (e.g. 27× at a = 3), so the writer is shown how earlier recipes
already showed the same value (the last 6, from all element prompts in this folder and those written in this run
on the same GPU) and asked to show something clearly different. Running on a small selection gives fewer hints.

### Step 2: element images
One image per concept at `--input-size` (768), with the targets' generator. The seed comes from the recipe, so an
element image is the same whatever the selection. → `ideas/r_0001/<category>.jpeg`

### Step 3: recipe folders
Per selected recipe, as in v4: `r_0001_a3/input_k.jpeg` (object, inspiration, A, B, C, …), `groups.json`,
`recipe.json`; review pages `_review/sets_XX.jpeg` (target + inputs).

---

## `concepts_common.py`

Shared by both scripts: the writer instructions (`EXPANDED_PROMPT`, `ELEMENT_PROMPT`), `WRITER_VERSION`, prompt
lengths (`WORDS`), painting media, negative prompt, generators; the language model and the renderer; vocabulary
loading; the writing functions; per-GPU workers; the v4 file layout (`write_folder`); the review pages.

---

## Output folder

```
output/concepts/targets_a3/
  ideas.jsonl                      plans: idea, kind, seed idea, use
  recipes.jsonl                    one recipe per target (element prompts filled by generate_elements.py)
  sources/r_0001_a3.jpeg           targets                                   [targets]
  ideas/r_0001/<category>.jpeg     element images                            [elements]
  r_0001_a3/input_0..k.jpeg        recipe folder: inputs,                    [elements]
            groups.json            {"image", "decomposable", "n_inputs", "attributes", "n", "generator", ...}
            recipe.json            the recipe + "inputs" (input_k: category: value)
  _work/run.json                   the design of this folder
  _work/renderer.json              the generator of this folder
  _work/plans.jsonl, prompts.jsonl
  _review/balance.json, targets_XX.jpeg, sets_XX.jpeg
```

`groups.json` keeps v4's `"n"` (= attributes + 1) for readers written for v4, next to `"attributes"` and
`"n_inputs"` (= attributes + 2).

---

## Options

**`generate_targets.py`**

| Option | Default | Meaning |
|---|---|---|
| `--idea-seeds` | `ideas_10kinds.json` | the curated ideas |
| `--vocab` | `concept_vocab_v4b.json` | the concept vocabulary (pass `concept_vocab_v4c.json` for new runs) |
| `--out` | `output/concepts/targets_a3` | output folder |
| `--uses` | 6 | concept sets per idea |
| `--attributes` | 3 | attributes per target, 0–5 |
| `--targets` | all | run only the first N plans |
| `--seed` | 1 | seed of sampling ties, writing and rendering |
| `--dry-run`, `--no-benchmark` | off | plans, prompts, examples, 3-image benchmark |
| `--rewrite-prompts` | off | write the expanded prompts again (also drops saved element prompts) |
| `--target-size` | 1024 | target size |

**`generate_elements.py`**

| Option | Default | Meaning |
|---|---|---|
| `--out` | required | a `generate_targets.py` folder |
| `--all` / `--ids` / `--ids-file` | one required | which targets |
| `--vocab` | the targets run's | checked against `_work/run.json` |
| `--dry-run`, `--no-benchmark` | off | element prompts of 3 recipes, 3-image benchmark |
| `--rewrite-elements` | off | write the element prompts of the selection again |
| `--input-size` | 768 | element image size |

**Both:** `--gpus` (`0`; e.g. `0,1,2,3`), `--generator` (`qwen-2.1-turbo` | `qwen-2.1` | `qwen-2512`), `--steps`,
`--cfg`, `--model`, `--offload`, `--writer-model`, `--sec-per-image`, `--rows`.

---

## Reproducibility and safety

- **One design per folder:** `--idea-seeds`, `--vocab` (file hashes), `--uses`, `--attributes` and `--seed` are
  recorded in `_work/run.json`; a run with other values is refused. Use a new `--out` for a new design.
- **One generator per folder:** `_work/renderer.json`.
- **Seeds** per plan, from `base = seed × 10,000,000 + plan index × 100`: target `base + a`, element k
  `base + 10 + k`, expanded prompt `base + 50 + a`, element prompts `base + 70`.
- **Reuse:** an expanded prompt is reused if its key matches (idea, concept names, attributes, `WRITER_VERSION`,
  writer model); element prompts likewise (concept names, `WRITER_VERSION`, writer model). Existing images are
  skipped.
- **`WRITER_VERSION` (now 2):** raise it when an instruction changes, so old prompts are rewritten. **But never
  rerun `generate_targets.py` on a folder whose targets are already rendered after raising it:** it would
  rewrite the prompts and keep the images, which would then no longer match. The camera line in
  `EXPANDED_PROMPT` was changed after `targets_a3` was rendered; with the version still 2, a rerun of `targets_a3`
  keeps its original prompts (safe), and new folders get the new line.

## Multiple GPUs

Sampling runs once in the main process (global balance). Writing and rendering are split over one worker process
per GPU (`--gpus 0,1,2,3`), each with its own progress bar. Finished work is kept: after a failure, rerun the same
command.

## Time (1800 targets, 4 GPUs)

| Run | Work | Estimate |
|---|---|---|
| `generate_targets.py`, a = 3 | 1800 prompts + 1800 targets | ~2 h measured (prompt writing is the slow part) |
| `generate_elements.py --all`, a = 3 | 1800 calls + 9000 images (768 px) | ~2.5–3 h |
| `generate_elements.py --all`, a = 5 | 1800 calls + 12,600 images | ~3.5–4 h |

The dry runs print the measured seconds per prompt and per image and the estimate. Running `generate_elements.py`
only on the targets you keep after checking them saves the rest.

## Known limits

- **Concept visibility:** with many attributes (a = 5) later concepts can fade; check the review pages (or a
  VLM check) before making the inputs.
- **Plain backgrounds** in recipes without an environment (about 40% at a = 3); at a = 5 every target has one, and
  about 10% are plain-type environments (high key, low key, seamless or gradient backdrop).
- **Independent sampling:** lighting and environment can mismatch (a sun halo in an empty gallery); the writer is
  told that a natural phenomenon brings its own sky.
- **"sharp focus"** in the ending works against four sampled blur environments (shallow depth of field, motion
  blur, tilt-shift, city bokeh).
- **No negative prompt:** with Turbo (CFG 1) it has no effect.
- **Each idea is used 6 times;** its targets can share a motif. Keep all targets of one idea, across a3 and a5,
  in the same train/validation split.
- **License:** Qwen-Image-2.1(-Turbo) is under the Qwen Research License (a released model trained on its images
  must say "Built with Qwen").
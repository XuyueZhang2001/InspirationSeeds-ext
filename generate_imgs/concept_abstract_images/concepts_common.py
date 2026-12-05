"""
concepts_common.py -- shared parts of generate_targets.py and generate_elements.py (Type 4 source images).
The writer instructions, generators, seeds and file formats are those of generate_concept_sets_v4.py, so the
two scripts together produce the same output folder structure as v4.
Last modified: 2026-11-28
"""

import gc
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WRITER_VERSION = 2          # the instructions below are v4's; increase when one changes (saved prompts are rewritten)
POSITIVE_MAGIC = ", Ultra HD, 4K, cinematic composition."  # suffix recommended for English Qwen-Image(-2512) prompts
NEGATIVE_PROMPT = ["additional object", "weather", "people"]  # for the targets; "weather" dropped for weather recipes
WORDS = {0: (100, 130), 1: (120, 150), 2: (150, 180), 3: (170, 200), 4: (200, 230), 5: (220, 260)}  # expanded prompt length per number of
#                                                                     attributes (v4's n=2,3,4 = 1,2,3); 4-5: (180, 200)
PAINTING_MEDIA = {"watercolor", "oil paint", "gouache", "ink wash", "cyanotype"}  # no "photorealistic" with these

# ---------------------------------------------------------------------------------------------------------------
# instructions for the language model (unchanged from generate_concept_sets_v4.py)
# ---------------------------------------------------------------------------------------------------------------
EXPANDED_PROMPT = """You write one prompt for a text-to-image model. It turns a vague idea into one concrete,
detailed image that combines a fixed set of visual concepts.

Idea: "{idea}"
Concepts (category: value = what it gives the image):
{concepts}

Write ONE prompt of {min_words} to {max_words} words describing a single image of {object}.
- Give every concept its own sentence; each must be clearly visible, in a small or big way. Keep each concept's
  visual signature recognizable, but let it change the object itself (its form, surface, construction or
  surroundings) instead of being stuck on top. Never "covered with", "printed with", "decorated with".
- Never name the inspiration or any reference object; describe their visual qualities instead.
- Add nothing that is not asked: no extra objects, colors, lights or styles.
- {background_rule}
- A color concept decides the hues; without one keep natural colors. A natural optical phenomenon brings its own
  sky and wins over a contradicting background.
- One sentence on composition and viewpoint (angle and framing only), without camera or lens effects
  unless a concept asks for them. End with "{ending}".
Answer with the prompt text only."""

ELEMENT_PROMPT = """You write prompts for a text-to-image model: one reference photograph per visual concept. Each
image shows its concept clearly and nothing else of the list, so that a viewer could name the concept from the
image alone.

Concepts (category: value = what it means):
{concepts}

What each image shows:
  object:      the plain {object} alone, in a simple neutral material, no pattern, on a plain neutral background
  inspiration: the phenomenon itself, photographed in its natural setting
  geometry:    a different, plain thing (not {object}) whose overall form clearly shows the geometry
  lighting:    a simple scene with plain objects (not {object}) in which the optical effect is obvious
  color:       a scene dominated by the color or palette, without a notable pattern or material; for a painting
               medium, a simple still life painted in that medium
  material:    a close-up of the material or pattern itself, in its natural colors
  environment: the setting itself, empty, with no main subject
{avoid}
For each concept 40 to 70 words, soft even light unless the concept is about light, ending with "high detail".{note}
Answer with JSON only, one key per category: {keys}"""

# image generators: Diffusers pipeline class, number of steps (None = the checkpoint's own schedule), CFG (None = the
# pipeline's default), prompt suffix
GENERATORS = {
    "qwen-2.1-turbo": {"model": "Qwen/Qwen-Image-2.1-Turbo", "pipeline": "QwenImage21Pipeline", "steps": None,
                       "cfg": None, "suffix": ""},
    "qwen-2.1": {"model": "Qwen/Qwen-Image-2.1", "pipeline": "QwenImage21Pipeline", "steps": 40, "cfg": None,
                 "suffix": ""},
    "qwen-2512": {"model": "Qwen/Qwen-Image-2512", "pipeline": "DiffusionPipeline", "steps": 50, "cfg": 4.0,
                  "suffix": POSITIVE_MAGIC},
}


def add_hardware_args(p, writer=True):
    """Arguments shared by both scripts: GPUs, generator, writer model, review pages; internal worker flags."""
    g = p.add_argument_group("hardware")
    g.add_argument("--gpus", default="0", help="Comma-separated GPU ids, e.g. 0,1,2,3 (one worker per GPU)")
    g.add_argument("--generator", choices=list(GENERATORS), default="qwen-2.1-turbo",
                   help="qwen-2.1-turbo (8 steps), qwen-2.1 (40 steps) or qwen-2512 (50 steps, CFG 4)")
    g.add_argument("--steps", type=int, default=None, help="Override the generator's number of steps")
    g.add_argument("--cfg", type=float, default=None, help="Override the generator's guidance scale")
    g.add_argument("--model", default=None, help="Override the generator's model id or local path")
    g.add_argument("--offload", action="store_true", help="CPU offload (for qwen-2512 on an A100 40 GB)")
    g.add_argument("--sec-per-image", type=float, default=None,
                   help="Rendering time per image for the estimate (default: measured by the dry-run benchmark)")
    if writer:
        g.add_argument("--writer-model", default="Qwen/Qwen3-VL-8B-Instruct", help="Language model of all writing")
    g.add_argument("--rows", type=int, default=6, help="Recipes per review page")
    p.add_argument("--worker", help=argparse_suppress())
    p.add_argument("--shard", type=int, default=0, help=argparse_suppress())
    p.add_argument("--num-shards", type=int, default=1, help=argparse_suppress())


def argparse_suppress():
    import argparse
    return argparse.SUPPRESS


def finish_hardware_args(args):
    args.gpu_list = [x.strip() for x in args.gpus.split(",") if x.strip()]
    spec = GENERATORS[args.generator]
    args.model = args.model or spec["model"]
    args.steps = args.steps or spec["steps"]
    args.cfg = args.cfg if args.cfg is not None else spec["cfg"]
    return args


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def file_hash(path: Path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def extract_json(text, opening):
    """The first JSON list ('[') or object ('{') in a model answer, or None."""
    closing = "]" if opening == "[" else "}"
    try:
        return json.loads(text[text.index(opening): text.rindex(closing) + 1])
    except (ValueError, json.JSONDecodeError):
        return None


def least(rng, options, key):
    """The option with the smallest key (= least used so far); random among ties."""
    return min(options, key=lambda o: (key(o), rng.random()))


def word_count(text):
    return len(re.findall(r"[\w'-]+", text))


def release_gpu():
    """Free the GPU memory of models the caller no longer references (call after `del model`)."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------------------------------------------
def load_vocab(path: Path):
    vocab = json.loads(Path(path).read_text())
    if vocab.get("version") != 4:
        raise SystemExit(f"{path} is not a v4-format vocabulary (concept_vocab_v4.json / concept_vocab_v4b.json)")
    return vocab


def values_of(vocab, category):
    """All values of a category as dicts: category, group, name, definition (None for objects)."""
    out = []
    for group, values in vocab["categories"][category]["groups"].items():
        for v in values:
            name, definition = (v, None) if isinstance(v, str) else (v["name"], v["definition"])
            out.append({"category": category, "group": group, "name": name, "definition": definition})
    return out


def concept_lines(elements):
    return "\n".join(f"- object: {e['name']}" if e["category"] == "object" else
                     f"- {e['category']}: {e['name']} = \"{e['definition']}\"" for e in elements)


def negative_prompt(elements):
    """The targets' negative prompt; without "weather" when the recipe's environment is a weather value."""
    weather = any(e["category"] == "environment" and e["group"] == "weather" for e in elements)
    return ", ".join(x for x in NEGATIVE_PROMPT if not (weather and x == "weather"))


# ---------------------------------------------------------------------------------------------------------------
# language model (all writing)
# ---------------------------------------------------------------------------------------------------------------
class LanguageModel:
    """Qwen3-VL in text-only mode."""

    def __init__(self, model_name):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        torch.backends.cuda.matmul.allow_tf32 = True  # A100: faster matmuls, same bf16 results
        self.torch, self.name = torch, model_name
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        self.model = self.model.to("cuda").eval()

    def generate(self, text, seed, temperature=0.8, max_new_tokens=700):
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": text}]}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt").to(self.model.device)
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                      temperature=temperature, top_p=0.95)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def write_expanded(idea, elements, writer, vocab, seed, note=""):
    """The expanded prompt of one recipe (v4's write_expanded): the idea turned into one detailed image of the object
    with every concept. Returns (text, ok); a template if no usable answer comes."""
    obj = elements[0]["name"]
    # min_w, max_w = WORDS.get(len(elements) - 2, (180, 200))
    min_w, max_w = WORDS[len(elements) - 2]
    painted = any(e["category"] == "color" and e["name"] in PAINTING_MEDIA for e in elements)
    has_environment = any(e["category"] == "environment" for e in elements)
    text = EXPANDED_PROMPT.format(
        idea=idea, concepts=concept_lines(elements), min_words=min_w, max_words=max_w, object=obj, note=note,
        background_rule=("The environment concept sets the background and atmosphere." if has_environment else
                         f"Background: {vocab['neutral_environment']}."),
        ending="high detail, sharp focus" if painted else "high detail, sharp focus, photorealistic")
    for attempt in range(2):
        answer = writer.generate(text, seed + attempt, temperature=0.8, max_new_tokens=500).strip()
        answer = re.sub(r"^(prompt|here is[^:]*):\s*", "", answer, flags=re.I).strip().strip('"')
        if word_count(answer) >= 0.6 * min_w:
            return answer, True
    fallback = f"{obj}, " + ", ".join(e["definition"] for e in elements[1:]) + \
        ("" if has_environment else f", {vocab['neutral_environment']}") + ", high detail, sharp focus"
    return fallback, False


def write_elements(elements, writer, history, seed, note=""):
    """The element prompts of one recipe (v4's write_elements): one reference image per concept. history:
    (category, value) -> how earlier recipes showed the same value; the last 6 are shown with "show something
    clearly different", so the element images of a value vary. Returns ({category: prompt}, ok)."""
    seen = [f"  {e['category']} / {e['name']}: " + " | ".join(history[e["category"], e["name"]][-6:])
            for e in elements if history.get((e["category"], e["name"]))]
    avoid = ("Already shown for these concepts in other images; show something clearly different:\n"
             + "\n".join(seen)) if seen else ""
    keys = ", ".join(f'"{e["category"]}"' for e in elements)
    text = ELEMENT_PROMPT.format(concepts=concept_lines(elements), object=elements[0]["name"], avoid=avoid,
                                 note=note, keys=keys)
    for attempt in range(2):
        data = extract_json(writer.generate(text, seed + attempt, temperature=0.7, max_new_tokens=900), "{")
        if isinstance(data, dict) and all(str(data.get(e["category"], "")).strip() for e in elements):
            return {e["category"]: str(data[e["category"]]).strip() for e in elements}, True
    return {e["category"]: f"{e['name']}, photograph, high detail" for e in elements}, False


def snippet(prompt, words=12):
    return " ".join(prompt.split()[:words])


# ---------------------------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------------------------
class Renderer:
    """The image generator (--generator), through its Diffusers pipeline. Steps, guidance and the negative prompt are
    passed only when the pipeline accepts them; Qwen-Image-2.1-Turbo keeps the 8-step schedule saved in its
    checkpoint (num_inference_steps is not passed unless --steps is given)."""

    def __init__(self, args):
        import diffusers
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True
        spec = GENERATORS[args.generator]
        if not hasattr(diffusers, spec["pipeline"]):
            raise SystemExit(f"diffusers has no {spec['pipeline']}: install Diffusers from GitHub source "
                             f"(pip install git+https://github.com/huggingface/diffusers) and transformers>=5.17")
        self.torch, self.suffix = torch, spec["suffix"]
        self.pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(args.model, torch_dtype=torch.bfloat16)
        if args.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda")
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
        params = inspect.signature(self.pipe.__call__).parameters
        self.kwargs = {}
        if args.steps:
            self.kwargs["num_inference_steps"] = args.steps
        guidance = next((g for g in ("true_cfg_scale", "guidance_scale") if g in params), None)
        cfg = args.cfg
        if guidance and cfg is not None:
            self.kwargs[guidance] = cfg
        elif guidance and isinstance(params[guidance].default, (int, float)):
            cfg = params[guidance].default
        self.negative = "negative_prompt" in params and (cfg or 0) > 1  # a negative prompt needs CFG
        self.description = (f"{args.model}: {args.steps or 'checkpoint default'} steps, "
                            f"{guidance or 'guidance'} {cfg if cfg is not None else 'default'}, negative prompt "
                            f"{'on' if self.negative else 'off (no CFG)'}")

    def __call__(self, prompt, size, seed, negative=None):
        kwargs = dict(self.kwargs)
        if negative and self.negative:
            kwargs["negative_prompt"] = negative
        return self.pipe(prompt=prompt + self.suffix, width=size, height=size,
                         generator=self.torch.Generator(device="cuda").manual_seed(seed), **kwargs).images[0]


def check_renderer(args):
    """One generator per output folder: images of another generator would otherwise be reused silently."""
    path = args.out / "_work" / "renderer.json"
    now = {"generator": args.generator, "model": args.model}
    if path.exists() and json.loads(path.read_text()) != now:
        raise SystemExit(f"{args.out} was rendered with {json.loads(path.read_text())}; use another --out for {now}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(now))


# ---------------------------------------------------------------------------------------------------------------
# per-GPU workers
# ---------------------------------------------------------------------------------------------------------------
def run_job(args, job, jobs, script):
    """One GPU: the job runs here. Several GPUs: one worker process per GPU (the same script with --worker), each on
    a shard of the work; finished work is kept, so a rerun after a failure resumes."""
    if len(args.gpu_list) == 1:
        jobs[job](args, 0, 1, args.gpu_list[0])
        return
    print(f"{job}: {len(args.gpu_list)} workers on GPUs {','.join(args.gpu_list)}")
    procs = []
    for shard, gpu in enumerate(args.gpu_list):
        cmd = [sys.executable, os.path.abspath(script), *sys.argv[1:], "--worker", job,
               "--shard", str(shard), "--num-shards", str(len(args.gpu_list))]
        procs.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)))
    failed = [args.gpu_list[i] for i, p in enumerate(procs) if p.wait() != 0]
    if failed:
        raise SystemExit(f"{job}: the worker(s) on GPU {','.join(failed)} failed; rerun the same command to resume")


# ---------------------------------------------------------------------------------------------------------------
# output files (the v4 structure)
# ---------------------------------------------------------------------------------------------------------------
def target_path(out: Path, recipe_id):
    return out / "sources" / f"{recipe_id}.jpeg"


def element_path(out: Path, plan_id, category):
    return out / "ideas" / plan_id / f"{category}.jpeg"


def write_folder(r, out: Path, script):
    """The recipe folder in the decomposition format (as v4): input_k.jpeg (object, inspiration, A, ...),
    groups.json, recipe.json. score_sweep.py and build_dataset.py read it unchanged. groups.json keeps v4's "n"
    (concepts beyond the object = attributes + 1) for readers written for v4, next to "attributes" and "n_inputs"."""
    folder = out / r["id"]
    folder.mkdir(parents=True, exist_ok=True)
    for k, e in enumerate(r["elements"]):
        shutil.copyfile(element_path(out, r["idea_id"], e["category"]), folder / f"input_{k}.jpeg")
    (folder / "groups.json").write_text(json.dumps(
        {"image": str(target_path(out, r["id"])), "decomposable": True, "n_inputs": len(r["elements"]),
         "attributes": r["attributes"], "n": r["attributes"] + 1, "generator": script, "image_model": r["model"],
         "recipe": r["id"]}, indent=1))
    (folder / "recipe.json").write_text(json.dumps(
        dict(r, inputs=[f"input_{k}: {e['category']}: {e['value']}" for k, e in enumerate(r["elements"])]),
        indent=1, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------------------------
# review pages
# ---------------------------------------------------------------------------------------------------------------
def fit(path: Path, size):
    if path.exists():
        return Image.open(path).convert("RGB").resize((size, size))
    tile = Image.new("RGB", (size, size), "lightgrey")
    ImageDraw.Draw(tile).text((8, size // 2), "missing", fill="black")
    return tile


def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + ([line] if line else [])


def draw_target_pages(recipes, out: Path, rows_per_page, name="targets", tile=260):
    """One row per recipe: the target, then its id, kind, idea, concepts and the start of its prompt as text."""
    review = out / "_review"
    review.mkdir(exist_ok=True)
    font = ImageFont.load_default()
    gap, text_w = 10, 640
    width = gap * 3 + tile + text_w
    for page, start in enumerate(range(0, len(recipes), rows_per_page)):
        chunk = recipes[start:start + rows_per_page]
        sheet = Image.new("RGB", (width, len(chunk) * (tile + gap) + gap), "white")
        draw = ImageDraw.Draw(sheet)
        for row, r in enumerate(chunk):
            y = gap + row * (tile + gap)
            sheet.paste(fit(target_path(out, r["id"]), tile), (gap, y))
            lines = [f"{r['id']}   [{r['kind']}]   idea: \"{r['idea']}\""]
            lines += [f"  {e['category']}: {e['value']}" for e in r["elements"]]
            lines += [""] + wrap(r["expanded_prompt"], 105)[:max(1, (tile - 12 * len(lines)) // 12 - 1)]
            for k, line in enumerate(lines):
                draw.text((gap * 2 + tile, y + 2 + 12 * k), line, fill="black" if k == 0 else "dimgray", font=font)
        sheet.save(review / f"{name}_{page:02d}.jpeg", quality=90)
    return review


def draw_set_pages(recipes, out: Path, rows_per_page, name="sets", tile=220):
    """One row per recipe (as v4): the target, then its inputs with category: value."""
    review = out / "_review"
    review.mkdir(exist_ok=True)
    font = ImageFont.load_default()
    max_inputs = max(len(r["elements"]) for r in recipes)
    gap, head, cap = 10, 30, 30
    width = gap + (tile + gap) * (1 + max_inputs)
    for page, start in enumerate(range(0, len(recipes), rows_per_page)):
        chunk = recipes[start:start + rows_per_page]
        sheet = Image.new("RGB", (width, len(chunk) * (head + tile + cap + gap)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, r in enumerate(chunk):
            y = row * (head + tile + cap + gap)
            draw.text((gap, y + 4), f"{r['id']}  [{r['kind']}]  \"{r['idea']}\"", fill="black", font=font)
            draw.text((gap, y + 16), r["expanded_prompt"][:180], fill="dimgray", font=font)
            x = gap
            sheet.paste(fit(target_path(out, r["id"]), tile), (x, y + head))
            draw.text((x, y + head + tile + 4), "target", fill="black", font=font)
            for e in r["elements"]:
                x += tile + gap
                sheet.paste(fit(element_path(out, r["idea_id"], e["category"]), tile), (x, y + head))
                draw.text((x, y + head + tile + 4), f"{e['category']}: {e['value']}"[:34], fill="black", font=font)
        sheet.save(review / f"{name}_{page:02d}.jpeg", quality=90)
    return review
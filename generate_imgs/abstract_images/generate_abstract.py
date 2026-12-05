"""
generate_abstract_scenes.py -- purely abstract source images, as in the paper (Type 3): short vague ideas written
by a language model from a minimal instruction, each expanded in a second stage into three different concrete
stylistic interpretations (long, detailed prompts), rendered with Qwen-Image-2.1-Turbo (or Qwen-Image-2512).
300 ideas x 3 interpretations = 900 images. No concept list; the images are decomposed later by the SAE pipeline.
Last modified: 2026-11-28

PIPELINE (each stage saves its result; a rerun reuses what is done)
  0. Ideas     Qwen3-VL-8B (text only) gets only: "Write {k} short, vague ideas for images, 3 to 8 words each"
               (and to answer with a JSON list), no examples. The only check is among the ideas of this run, so
               no two ideas are expanded from the same starting point:
                 - exact:  the same words, ignoring case and punctuation
                           ("A goodbye on repeat." = "a goodbye on repeat")
                 - near:   the content words overlap too much (Jaccard >= --idea-max-overlap, default 0.5), after
                           dropping small words and simple endings
                           ("goodbyes that repeat forever" ~ "a goodbye on repeat": {goodby, repeat, forever} vs
                           {goodby, repeat} = 2/3)
               Synonyms are not caught ("the awe of being small" vs "the wonder of being tiny").
               After more than --max-duplicates rejected candidates the stage prints them and stops; a rerun
               continues from the saved ideas.
               -> ideas.jsonl
  1. Expanding One language-model call per idea, as in the paper: "give three different concrete stylistic
               interpretations" of the idea, each a long, specific text-to-image prompt (--min-words to
               --max-words), with three constraints: no element repeated (in one image, and the three
               interpretations share no main element), no text of any kind in the image, and positive, detailed
               wording (what is there, not what is absent). Asked again (up to 3 times) if the answer is not
               --interpretations prompts of at least 80% of --min-words.
               -> prompts.jsonl, one row per image (a_0001_1, a_0001_2, a_0001_3)
  2. Rendering One image per interpretation at --size (1024). 300 ideas x 3 interpretations = 900 images.
               The interpretations of one idea are siblings: keep them in the same train/validation split.
               -> sources/a_0001_1.jpeg, review pages _review/scenes_XX.jpeg (one row per idea)

DRY RUN (--dry-run): stages 0 and 1, the interpretations of the first idea, then a short benchmark: 3 images are
rendered (kept, not rendered again later) and the last two timed (--no-benchmark to skip it). The ideas and prompts
are saved and reused by the real run.

MULTIPLE GPUS (--gpus 0,1,2,3): the ideas are written in this process on the first GPU (the repeat check needs all
of them); expanding and rendering are split over one worker process per GPU.

IMAGE GENERATOR (--generator): qwen-2.1-turbo (default, 8 steps, CFG 1), qwen-2.1 (40 steps), qwen-2512 (50 steps,
true CFG 4, Apache 2.0). Qwen-Image-2.1(-Turbo) is under the Qwen Research License (a released model trained on its
images must say "Built with Qwen").

USAGE
  python generate_abstract_scenes.py --ideas 5 --dry-run                                   # try it, see the speed
  python generate_abstract_scenes.py --ideas 300 --gpus 0,1,2,3                          # 900 images
"""

import argparse
import gc
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

WRITER_VERSION = 3          # increase when EXPAND_PROMPT changes (saved prompts are then rewritten)
POSITIVE_MAGIC = ", Ultra HD, 4K, cinematic composition."  # suffix recommended for Qwen-Image-2512
STOPWORDS = set("""a an the of in on at to for from with without into onto over under through between about
and or but nor so yet as than then that this these those it its itself is are was were be been being
who whom which what where when while how why there here no not never ever only just still again
one all every each some any more most less least very too by up down out off away back""".split())

IDEA_PROMPT = """Write {k} short, vague ideas for images, 3 to 8 words each.
Answer with a JSON list of strings only."""

EXPAND_PROMPT = """Here is a vague concept for an image: "{idea}".
Give {m} different concrete stylistic interpretations of it. Write each as a longer, more specific prompt for a
text-to-image model, {min_words} to {max_words} words.
Each prompt:
- shows every element once: no rows, grids, crowds or many copies of the same thing, or reptition of one element; and the {m} interpretations
  share no main element,
- has no text in the image: no letters, words, numbers, signs or labels,
- is detailed and positive: describe what is in the image (forms, materials, colors, light, composition)
- avoid distortion, blur, low quality, or any negative wording.
  
Answer with a JSON list of {m} strings only."""

GENERATORS = {  # steps None / cfg None = the checkpoint's or pipeline's own default
    "qwen-2.1-turbo": {"model": "Qwen/Qwen-Image-2.1-Turbo", "pipeline": "QwenImage21Pipeline", "steps": None,
                       "cfg": None, "suffix": ""},
    "qwen-2.1": {"model": "Qwen/Qwen-Image-2.1", "pipeline": "QwenImage21Pipeline", "steps": 40, "cfg": None,
                 "suffix": ""},
    "qwen-2512": {"model": "Qwen/Qwen-Image-2512", "pipeline": "DiffusionPipeline", "steps": 50, "cfg": 4.0,
                  "suffix": POSITIVE_MAGIC},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Abstract idea -> long scene prompt -> Qwen-Image (Type 3 style)")
    g = p.add_argument_group("dataset")
    g.add_argument("--out", type=Path, default=Path("output/abstract/v1"))
    g.add_argument("--ideas", type=int, default=300, help="Number of ideas (images = ideas x --interpretations)")
    g.add_argument("--interpretations", type=int, default=3, help="Stylistic interpretations (images) per idea")
    g.add_argument("--seed", type=int, default=0)
    g = p.add_argument_group("modes")
    g.add_argument("--dry-run", action="store_true", help="Ideas and prompts, examples, benchmark; no full render")
    g.add_argument("--no-benchmark", action="store_true", help="Dry run without the 3-image benchmark")
    g.add_argument("--rewrite-ideas", action="store_true", help="Write the ideas again (ideas.jsonl is replaced)")
    g.add_argument("--rewrite-prompts", action="store_true", help="Write all prompts again")
    g = p.add_argument_group("writing")
    g.add_argument("--writer-model", default="Qwen/Qwen3-VL-8B-Instruct")
    g.add_argument("--idea-batch", type=int, default=25, help="Ideas asked for per call")
    g.add_argument("--idea-max-overlap", type=float, default=0.5,
                   help="Reject an idea whose content words overlap an accepted one this much (Jaccard, 0-1)")
    g.add_argument("--max-duplicates", type=int, default=300,
                   help="Stage 0 prints the rejected ideas and stops after more than this many")
    g.add_argument("--min-words", type=int, default=150, help="Shortest interpretation prompt")
    g.add_argument("--max-words", type=int, default=220, help="Longest interpretation prompt")
    g = p.add_argument_group("hardware")
    g.add_argument("--gpus", default="0", help="Comma-separated GPU ids, one worker per GPU")
    g.add_argument("--generator", choices=list(GENERATORS), default="qwen-2.1-turbo")
    g.add_argument("--steps", type=int, default=None, help="Override the generator's number of steps")
    g.add_argument("--cfg", type=float, default=None, help="Override the generator's guidance scale")
    g.add_argument("--model", default=None, help="Override the generator's model id or local path")
    g.add_argument("--offload", action="store_true", help="CPU offload (qwen-2512 on a 40 GB GPU)")
    g.add_argument("--size", type=int, default=1024, help="Image size")
    g.add_argument("--rows", type=int, default=6, help="Ideas (rows) per review page")
    p.add_argument("--worker", choices=["write", "render"], help=argparse.SUPPRESS)
    p.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.gpu_list = [x.strip() for x in args.gpus.split(",") if x.strip()]
    spec = GENERATORS[args.generator]
    args.model = args.model or spec["model"]
    args.steps = args.steps or spec["steps"]
    args.cfg = args.cfg if args.cfg is not None else spec["cfg"]
    return args


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def extract_json_list(text):
    try:
        return json.loads(text[text.index("["): text.rindex("]") + 1])
    except (ValueError, json.JSONDecodeError):
        return None


def word_count(text):
    return len(re.findall(r"[\w'-]+", text))


def release_gpu():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class LanguageModel:
    """Qwen3-VL in text-only mode."""

    def __init__(self, model_name):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        torch.backends.cuda.matmul.allow_tf32 = True
        self.torch = torch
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


# ---------------------------------------------------------------------------------------------------------------
# stage 0: ideas, all different
# ---------------------------------------------------------------------------------------------------------------
def idea_key(text):
    """Words, lower case, no punctuation: the same key = an exact duplicate."""
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def stem(word):
    """A rough stem: one ending (ing, ed, ly, s) and a final e removed ("goodbyes", "goodbye" -> "goodby")."""
    for ending in ("ing", "ed", "ly", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.endswith("ss"):
            word = word[:-len(ending)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def content_words(text):
    return {stem(w) for w in re.findall(r"[a-z']+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def overlap(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def find_duplicate(candidate, known, max_overlap):
    """known: [(text, key, content words)]. Returns (the known idea it repeats, 'exact' or 'near'), or None."""
    key, words = idea_key(candidate), content_words(candidate)
    for text, k, w in known:
        if key == k:
            return text, "exact"
        if overlap(words, w) >= max_overlap:
            return text, "near"
    return None


def stage_ideas(args):
    """Returns args.ideas ideas [{"id": "a_0001", "idea": ...}], all different from each other (docstring)."""
    path = args.out / "ideas.jsonl"
    ideas = [] if args.rewrite_ideas else read_jsonl(path)
    if len(ideas) >= args.ideas:
        return ideas[:args.ideas]
    print(f"stage 0: writing ideas ({len(ideas)} saved, {args.ideas} needed)")
    texts = [x["idea"] for x in ideas]
    entry = lambda t: (t, idea_key(t), content_words(t))
    known = [entry(t) for t in texts]  # only the ideas of this run
    writer = LanguageModel(args.writer_model)
    rejected = []  # (candidate, the idea it repeats, exact or near)
    bar = tqdm(total=args.ideas, initial=len(texts), desc="ideas", unit="idea")
    calls, max_calls = 0, 20 * math.ceil(args.ideas / args.idea_batch) + 10
    while len(texts) < args.ideas and calls < max_calls and len(rejected) <= args.max_duplicates:
        answer = writer.generate(IDEA_PROMPT.format(k=args.idea_batch), seed=args.seed * 100_000 + len(texts) * 100 + calls,
                                 temperature=1.0)
        calls += 1
        candidates = [str(c).strip().strip('"').rstrip(".") for c in (extract_json_list(answer) or [])]
        for c in candidates:
            if len(texts) >= args.ideas or not 2 <= word_count(c) <= 10:
                continue
            repeat = find_duplicate(c, known, args.idea_max_overlap)
            if repeat:
                rejected.append((c, *repeat))
                continue
            known.append(entry(c))
            texts.append(c)
            bar.update(1)
    bar.close()
    n_exact = sum(1 for r in rejected if r[2] == "exact")
    print(f"stage 0: {len(texts)} ideas after {calls} calls; rejected {len(rejected)} "
          f"({n_exact} exact, {len(rejected) - n_exact} near duplicates)")
    if len(rejected) > args.max_duplicates or len(texts) < args.ideas:
        print(f"[stop] {len(rejected)} rejected ideas (more than --max-duplicates {args.max_duplicates}) or too "
              f"few ideas; the rejected ones:")
        for c, first, how in rejected:
            print(f"  {how:5s} {c!r}  repeats  {first!r}")
    ideas = [{"id": f"a_{i + 1:04d}", "idea": t} for i, t in enumerate(texts)]
    write_jsonl(path, ideas)
    del writer
    release_gpu()
    return ideas[:args.ideas]


# ---------------------------------------------------------------------------------------------------------------
# stage 1: stylistic interpretations of each idea
# ---------------------------------------------------------------------------------------------------------------
def prompt_key(idea, args):
    return json.dumps([idea["idea"], WRITER_VERSION, args.writer_model, args.interpretations, args.min_words,
                       args.max_words])


def expand(idea, writer, args, seed):
    """The interpretations of one idea, one call. Asked again (up to 3 times) when the answer does not hold
    --interpretations prompts of at least 80% of --min-words; the best attempt is kept. Returns prompts.jsonl rows."""
    text = EXPAND_PROMPT.format(idea=idea["idea"], m=args.interpretations, min_words=args.min_words,
                                max_words=args.max_words)
    long_enough = lambda p: word_count(p) >= 0.8 * args.min_words
    best = []
    for attempt in range(3):
        answer = writer.generate(text, seed + attempt, temperature=0.9, max_new_tokens=500 * args.interpretations)
        found = [str(x).strip() for x in (extract_json_list(answer) or []) if str(x).strip()][:args.interpretations]
        if sum(map(long_enough, found)) > sum(map(long_enough, best)):
            best = found
        if len(best) == args.interpretations and all(map(long_enough, best)):
            break
    return [{"id": f"{idea['id']}_{k + 1}", "idea_id": idea["id"], "idea": idea["idea"], "interpretation": k + 1,
             "key": prompt_key(idea, args), "prompt": p, "words": word_count(p), "short": not long_enough(p),
             "writer": f"llm:{args.writer_model}:v{WRITER_VERSION}"} for k, p in enumerate(best)]


def job_write(args, shard, n_shards, gpu):
    work = args.out / "_work"
    todo = json.loads((work / "todo_write.json").read_text())[shard::n_shards]
    out_path = work / f"prompts_{shard}.jsonl"
    done = {x["idea_id"] for x in read_jsonl(out_path)}
    todo = [x for x in todo if x["id"] not in done]
    if not todo:
        return
    writer = LanguageModel(args.writer_model)
    with open(out_path, "a") as f:
        for idea in tqdm(todo, desc=f"[gpu {gpu}] expanding", unit="idea", position=shard):
            index = int(idea["id"].split("_")[1])
            rows = expand(idea, writer, args, seed=args.seed * 1_000_000 + index * 10) or [
                {"id": f"{idea['id']}_0", "idea_id": idea["id"], "idea": idea["idea"], "interpretation": 0,
                 "key": prompt_key(idea, args), "prompt": "", "words": 0, "short": True, "failed": True}]
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            f.flush()
    del writer
    release_gpu()


# ---------------------------------------------------------------------------------------------------------------
# stage 2: rendering
# ---------------------------------------------------------------------------------------------------------------
class Renderer:
    """The image generator through its Diffusers pipeline; steps, guidance and the negative prompt are passed only
    when given and accepted (Qwen-Image-2.1-Turbo keeps the 8-step schedule saved in its checkpoint)."""

    def __init__(self, args):
        import diffusers
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True
        spec = GENERATORS[args.generator]
        if not hasattr(diffusers, spec["pipeline"]):
            raise SystemExit(f"diffusers has no {spec['pipeline']}: install Diffusers from GitHub source and "
                             f"transformers>=5.17")
        self.torch, self.suffix = torch, spec["suffix"]
        self.pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(args.model, torch_dtype=torch.bfloat16)
        if args.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda")
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
        params = inspect.signature(self.pipe.__call__).parameters
        self.kwargs = {"num_inference_steps": args.steps} if args.steps else {}
        guidance = next((g for g in ("true_cfg_scale", "guidance_scale") if g in params), None)
        cfg = args.cfg
        if guidance and cfg is not None:
            self.kwargs[guidance] = cfg
        elif guidance and isinstance(params[guidance].default, (int, float)):
            cfg = params[guidance].default
        self.description = f"{args.model}: {args.steps or 'checkpoint default'} steps, {guidance} {cfg}"

    def __call__(self, prompt, size, seed):
        return self.pipe(prompt=prompt + self.suffix, width=size, height=size,
                         generator=self.torch.Generator(device="cuda").manual_seed(seed), **self.kwargs).images[0]


def image_path(args, row):
    return args.out / "sources" / f"{row['id']}.jpeg"


def render_seed(args, row):
    return args.seed * 1_000_000 + int(row["idea_id"].split("_")[1]) * 10 + row["interpretation"]


def job_render(args, shard, n_shards, gpu):
    rows = [r for r in read_jsonl(args.out / "prompts.jsonl") if r["prompt"]][shard::n_shards]
    todo = [r for r in rows if not image_path(args, r).exists()]
    if not todo:
        return
    render = Renderer(args)
    for r in tqdm(todo, desc=f"[gpu {gpu}] rendering", unit="img", position=shard):
        path = image_path(args, r)
        path.parent.mkdir(parents=True, exist_ok=True)
        render(r["prompt"], args.size, render_seed(args, r)).convert("RGB").save(path, quality=95)


JOBS = {"write": job_write, "render": job_render}


def run_job(args, job):
    """One GPU: the job runs here. Several GPUs: one worker process per GPU, each on a shard."""
    if len(args.gpu_list) == 1:
        JOBS[job](args, 0, 1, args.gpu_list[0])
        return
    print(f"{job}: {len(args.gpu_list)} workers on GPUs {','.join(args.gpu_list)}")
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--worker", job,
                               "--shard", str(shard), "--num-shards", str(len(args.gpu_list))],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
             for shard, gpu in enumerate(args.gpu_list)]
    failed = [args.gpu_list[i] for i, p in enumerate(procs) if p.wait() != 0]
    if failed:
        raise SystemExit(f"{job}: the worker(s) on GPU {','.join(failed)} failed; rerun the same command to resume")


def check_renderer(args):
    """One generator per output folder, so images of another generator are never reused silently."""
    path = args.out / "_work" / "renderer.json"
    now = {"generator": args.generator, "model": args.model}
    if path.exists() and json.loads(path.read_text()) != now:
        raise SystemExit(f"{args.out} was rendered with {json.loads(path.read_text())}; use another --out")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(now))


def draw_pages(args, rows, tile=300):
    """Review pages: one row per idea (its interpretations side by side), captioned with the idea."""
    review = args.out / "_review"
    review.mkdir(exist_ok=True)
    font, gap, head, cap = ImageFont.load_default(), 10, 16, 14
    by_idea = {}
    for r in rows:
        by_idea.setdefault(r["idea_id"], []).append(r)
    groups = list(by_idea.values())
    per_row = max(len(g) for g in groups)
    for page, start in enumerate(range(0, len(groups), args.rows)):
        chunk = groups[start:start + args.rows]
        sheet = Image.new("RGB", (gap + per_row * (tile + gap), len(chunk) * (head + tile + cap + gap)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, group in enumerate(chunk):
            y = row * (head + tile + cap + gap)
            draw.text((gap, y + 2), f"{group[0]['idea_id']}  \"{group[0]['idea']}\"", fill="black", font=font)
            for i, r in enumerate(group):
                x = gap + i * (tile + gap)
                path = image_path(args, r)
                img = Image.open(path).convert("RGB").resize((tile, tile)) if path.exists() else \
                    Image.new("RGB", (tile, tile), "lightgrey")
                sheet.paste(img, (x, y + head))
                draw.text((x, y + head + tile + 2), r["prompt"][:46], fill="dimgray", font=font)
        sheet.save(review / f"scenes_{page:02d}.jpeg", quality=90)
    return review


def benchmark(args, rows, count=3):
    """Renders the first `count` images (kept) and times all but the first; returns seconds per image."""
    check_renderer(args)
    render = Renderer(args)
    print(f"\nbenchmark: {render.description}")
    times = []
    for r in tqdm(rows[:count], desc="benchmark", unit="img"):
        path = image_path(args, r)
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        render(r["prompt"], args.size, render_seed(args, r)).convert("RGB").save(path, quality=95)
        times.append(time.time() - t0)
    del render
    release_gpu()
    timed = times[1:] or times
    return sum(timed) / len(timed)


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------
def main():
    args = parse_args()
    if args.worker:
        JOBS[args.worker](args, args.shard, args.num_shards, os.environ.get("CUDA_VISIBLE_DEVICES", "?"))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_list[0]
    work = args.out / "_work"
    work.mkdir(parents=True, exist_ok=True)

    # ---- stage 0: ideas ----
    ideas = stage_ideas(args)

    # ---- stage 1: prompts (saved ones reused when the idea and settings are unchanged) ----
    saved = {}  # idea id -> its rows
    for x in ([] if args.rewrite_prompts else read_jsonl(args.out / "prompts.jsonl")):
        saved.setdefault(x["idea_id"], []).append(x)
    prompts = {i["id"]: saved[i["id"]] for i in ideas if saved.get(i["id"]) and saved[i["id"]][0]["key"] == prompt_key(i, args)}
    todo = [i for i in ideas if i["id"] not in prompts]
    t0 = time.time()
    if todo:
        print(f"stage 1: expanding {len(todo)} idea(s) ({len(prompts)} reused) into {args.interpretations} "
              f"interpretations of {args.min_words}-{args.max_words} words")
        for old in work.glob("prompts_*.jsonl"):  # shards of an interrupted run: keep what still matches
            by_id = {i["id"]: i for i in ideas}
            write_jsonl(old, [x for x in read_jsonl(old)
                              if x["idea_id"] in by_id and x["key"] == prompt_key(by_id[x["idea_id"]], args)])
        (work / "todo_write.json").write_text(json.dumps(todo))
        run_job(args, "write")
        for shard_file in sorted(work.glob("prompts_*.jsonl")):
            for x in read_jsonl(shard_file):
                prompts.setdefault(x["idea_id"], [])
                prompts[x["idea_id"]] = [y for y in prompts[x["idea_id"]] if y["id"] != x["id"]] + [x]
            shard_file.unlink()
    missing = [i["id"] for i in ideas if i["id"] not in prompts]
    if missing:
        raise SystemExit(f"no prompts for {len(missing)} idea(s) (e.g. {missing[:3]}); rerun to resume")
    all_rows = [dict(r, generator=args.generator, model=args.model) for i in ideas for r in prompts[i["id"]]]
    write_jsonl(args.out / "prompts.jsonl", all_rows)  # failed ideas stay here (rerun with --rewrite-prompts)
    rows = [r for r in all_rows if r["prompt"]]
    n_incomplete = sum(1 for i in ideas if sum(1 for r in prompts[i["id"]] if r["prompt"]) < args.interpretations)

    words = sorted(r["words"] for r in rows)
    n_short = sum(1 for r in rows if r["short"])
    print(f"prompts: {len(rows)} for {len(ideas)} ideas in {args.out / 'prompts.jsonl'}; words min {words[0]}, "
          f"median {words[len(words) // 2]}, max {words[-1]}"
          + (f"; {n_short} shorter than 80% of --min-words" if n_short else "")
          + (f"; {n_incomplete} idea(s) with fewer than {args.interpretations} interpretations" if n_incomplete else ""))
    if todo:
        print(f"expanding: {(time.time() - t0) / 60:.1f} min for {len(todo)} idea(s) on {len(args.gpu_list)} GPU(s)")

    if args.dry_run:
        first = [r for r in rows if r["idea_id"] == rows[0]["idea_id"]]
        print(f"\n{first[0]['idea_id']}  idea \"{first[0]['idea']}\"")
        for r in first:
            print(f"  interpretation {r['interpretation']} ({r['words']} words): {r['prompt']}")
        sec = None if args.no_benchmark else benchmark(args, rows)
        if sec:
            hours = len(rows) * sec / len(args.gpu_list) / 3600
            print(f"\nrendering: {len(rows)} images x {sec:.1f} s / {len(args.gpu_list)} GPU(s) = about {hours:.1f} h "
                  f"(benchmark images in {args.out / 'sources'})")
        return

    # ---- stage 2: rendering ----
    check_renderer(args)
    run_job(args, "render")
    review = draw_pages(args, rows)
    print(f"done: {len(rows)} images in {args.out / 'sources'}, review pages {review}/scenes_*.jpeg")


if __name__ == "__main__":
    main()
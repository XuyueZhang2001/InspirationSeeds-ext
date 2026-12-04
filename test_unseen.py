"""test_unseen.py -- test a trained multi-reference LoRA on unseen inputs: simple objects generated on the fly.

The training inputs are Kandinsky decompositions of source images; this script checks what the model does
with ordinary object images it has never seen, for 2, 3 and 4 inputs, without and with a designated main.

Steps
    1. Object images: FLUX.1 Kontext (the base model, before the LoRA is loaded) generates one image per
       object prompt (text-to-image, no reference). They are cached in --objects-dir and reused by later
       runs (also with another LoRA), so every model is tested on the same inputs.
    2. Test sets: for every n in --n-inputs, --sets-per-n random sets of n different objects (seeded,
       stored in <output-dir>/sets.json and reused when the script is run again).
    3. Generation with the LoRA: for every set and seed, one image without a main and one per main
       (main = input 1 ... n), for every --main-guidance weight (the no-main image does not depend on it).
    4. Metrics (CLIP image encoder of the Kandinsky 2.2 prior, as in eval_multiref.py; no targets exist):
         designated output, main k:
           hit        input k is the input most similar to the output (input_acc; chance 1 / n)
           cos_main   CLIP(output, input k)
           margin     cos_main - max over the other inputs of CLIP(output, input i)
           lift_none  cos_main - CLIP(no-main output of the same set and seed, input k): how much the
                      designation pulls the output toward input k compared with no designation
           near_copy  cos_main >= --copy-max
         no-main output:
           near_copy  max over the inputs of CLIP(output, input i) >= --copy-max
           balance    min / max over the inputs of CLIP(output, input i) (1 = every input used equally)

Output (<output-dir>)
    sets.json                 the test sets (object indices and prompts)
    images/<set>__<cond>__seed<s>.jpeg       generated images (cond: none, main<k>, main<k>__mg<w>)
    sheet_<set>.jpeg          inputs on top, then one row per seed (and guidance weight): no main, main = 1 ... n
    metrics.csv, summary.json and a table on the console (by number of inputs and guidance weight)

Usage
    python test_unseen.py --lora runs/v4_lowlr_hs_avg/checkpoint-avg_003000-006000/lora \\
        --output-dir outputs/unseen/lowlr_avg
    python test_unseen.py --lora runs/v4_lowlr_hs_avg/checkpoint-avg_003000-006000/lora \\
        --output-dir outputs/unseen/lowlr_avg_mg --main-guidance 1 1.25 --main-guidance-min-sigma 0.5
    python test_unseen.py --output-dir outputs/unseen/base          # base model without LoRA, for comparison
    python test_unseen.py --objects-file my_objects.txt ...          # own object prompts, one per line

Cost: about (1 + n * number of weights) images per set and seed, ~20-30 s each at 1024 px on one A100;
the defaults (3 sets for each of 2 / 3 / 4 inputs, 2 seeds, w = 1) give 66 images, about 30 min.

Original Inspiration Seeds (--original, 2026-12-03)
    The released LoRA of the paper (InspirationSeedsPaper/InspirationSeeds) with its own input format, as in
    generate.py: a 1024 x 1024 white grid with the first image top-left and the second bottom-right, the
    paper's prompt, guidance 4.0. It only takes 2 images and has no main, so only the 2-input sets are run,
    in both orders (cond "orig" = set order, "orig_swap" = reversed), to also see an order bias.
    Metrics as for the no-main images (near_copy, balance) plus first_dom: the top-left image is the
    input most similar to the output (0.5 = no order bias). Use the sets of an earlier run so the results
    compare with the no-main 2-input images of the multi-reference model:
        python test_unseen.py --original --sets-from outputs/unseen/lowlr_avg/sets.json \\
            --output-dir outputs/unseen/original
"""

import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from generate_multi import resolve_main_t
from multiref.conditioning import MultiRefKontextPipeline, load_rgb

OBJECTS = [
    "a red ceramic teapot", "a wooden rocking chair", "a knitted wool owl", "a brass pocket watch",
    "a cactus in a terracotta pot", "a vintage blue bicycle", "a striped seashell", "a brown leather boot",
    "an origami crane folded from gold paper", "a stained glass butterfly", "a moss-covered stone",
    "a porcelain vase with blue patterns", "a yellow rubber duck", "a copper kettle", "a white feather",
    "a pineapple", "a small lighthouse", "a hot air balloon", "a red-capped mushroom", "a glass jellyfish lamp",
    "a green tractor", "a violin", "a chocolate cupcake", "a snail", "a paper lantern", "a pair of sneakers",
    "a crystal geode", "a toy robot", "a sunflower", "a bonsai tree",
]
TEMPLATE = "{obj}, a single object, centered, studio photo on a plain light background"
CLIP_REPO = "kandinsky-community/kandinsky-2-2-prior"


def parse_args():
    p = argparse.ArgumentParser(description="Test a multi-reference LoRA on generated, unseen object images")
    p.add_argument("--lora", default=None, help="LoRA folder (e.g. runs/<run>_avg/checkpoint-avg_.../lora); none = base model")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/unseen/test"))
    p.add_argument("--objects-dir", type=Path, default=Path("outputs/unseen/objects"),
                   help="Cache of the generated object images (shared by every test run)")
    p.add_argument("--objects-file", type=Path, default=None, help="Object prompts, one per line (default: built-in list)")
    p.add_argument("--object-template", default=TEMPLATE, help="Prompt template of the object images ({obj})")
    p.add_argument("--object-size", type=int, default=768, help="Resolution of the object images")
    p.add_argument("--n-inputs", type=int, nargs="+", default=[2, 3, 4], help="Numbers of inputs to test")
    p.add_argument("--sets-per-n", type=int, default=3, help="Random test sets per number of inputs")
    p.add_argument("--num-seeds", type=int, default=2, help="Seeds per condition")
    p.add_argument("--seed", type=int, default=0, help="Seed of the set sampling and first generation seed")
    p.add_argument("--main-guidance", type=float, nargs="+", default=[1.0], help="Guidance weights of designated images")
    p.add_argument("--main-guidance-min-sigma", type=float, default=0.5)
    p.add_argument("--main-t", type=float, default=None, help="Default: from the LoRA's run (args.json), else 3")
    p.add_argument("--base-model", default="black-forest-labs/FLUX.1-Kontext-dev")
    p.add_argument("--ref-size", type=int, default=512)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--guidance-scale", type=float, default=3.5)
    p.add_argument("--copy-max", type=float, default=0.80, help="Near-copy threshold (as in eval_multiref.py)")
    p.add_argument("--no-metrics", action="store_true", help="Skip the CLIP metrics")
    p.add_argument("--tile", type=int, default=224, help="Tile size in the sheets")
    p.add_argument("--overwrite", action="store_true", help="Regenerate existing test images (not the objects)")
    p.add_argument("--sets-from", type=Path, default=None, help="Use the test sets of this sets.json (another run)")
    p.add_argument("--original", action="store_true",
                   help="Test the paper's released LoRA (2-image grid, no main) instead of --lora")
    p.add_argument("--original-lora", default="InspirationSeedsPaper/InspirationSeeds",
                   help="LoRA of --original (local path, HF repo or URL, as in generate.py)")
    p.add_argument("--original-guidance-scale", type=float, default=4.0, help="Guidance of --original (generate.py)")
    args = p.parse_args()
    args.role, args.layout = "tid", "canvas"  # resolve_main_t of generate_multi expects these
    return args


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def object_prompts(args):
    if args.objects_file:
        lines = [x.strip() for x in args.objects_file.read_text().splitlines()]
        return [x for x in lines if x and not x.startswith("#")]
    return list(OBJECTS)


def object_path(args, i, obj) -> Path:
    return args.objects_dir / f"{i:03d}_{slug(obj)}.jpeg"


def make_sets(args, n_objects):
    """Random sets of distinct objects per n; read from sets.json if it fits the request."""
    path = args.output_dir / "sets.json"
    if args.sets_from:
        sets = json.loads(args.sets_from.read_text())["sets"]
        if args.original:
            sets = [st for st in sets if len(st["objects"]) == 2]
        if any(max(st["objects"]) >= n_objects for st in sets):
            raise ValueError(f"{args.sets_from} uses more objects than the {n_objects} prompts")
        path.write_text(json.dumps({"request": {"sets_from": str(args.sets_from)}, "sets": sets}, indent=1))
        return sets
    want = {"n_inputs": args.n_inputs, "sets_per_n": args.sets_per_n, "seed": args.seed, "n_objects": n_objects}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("request") == want:
            return saved["sets"]
    rng = random.Random(args.seed)
    sets, seen = [], set()
    for n in args.n_inputs:
        if not 2 <= n <= 4:
            raise ValueError(f"--n-inputs: {n} is not in 2..4")
        made = 0
        while made < args.sets_per_n:
            idx = tuple(rng.sample(range(n_objects), n))
            if frozenset(idx) in seen:
                continue
            seen.add(frozenset(idx))
            sets.append({"name": f"n{n}_{made}", "objects": list(idx)})
            made += 1
    path.write_text(json.dumps({"request": want, "sets": sets}, indent=1))
    return sets


def conditions(n, weights):
    """(tag, main index or None, weight) of one set and seed."""
    out = [("none", None, 1.0)]
    for k in range(n):
        for w in weights:
            out.append((f"main{k + 1}" + (f"__mg{w:g}" if w != 1.0 else ""), k, w))
    return out


def image_path(args, name, tag, seed) -> Path:
    return args.output_dir / "images" / f"{name}__{tag}__seed{seed:03d}.jpeg"


# --------------------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------------------
@torch.no_grad()
def generate_objects(pipe, args, prompts):
    args.objects_dir.mkdir(parents=True, exist_ok=True)
    todo = [(i, o) for i, o in enumerate(prompts) if not object_path(args, i, o).exists()]
    for j, (i, obj) in enumerate(todo):
        s = args.object_size
        image = pipe(prompt=args.object_template.format(obj=obj), height=s, width=s, max_area=s * s,
                     num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
                     generator=torch.Generator(device="cuda").manual_seed(1000 + i)).images[0]
        image.save(object_path(args, i, obj), quality=95)
        print(f"[object {j + 1}/{len(todo)}] {obj}")
    (args.objects_dir / "objects.json").write_text(json.dumps(
        {"template": args.object_template, "objects": prompts}, indent=1))


@torch.no_grad()
def generate_tests(pipe, args, sets, prompts):
    (args.output_dir / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(st, s, c) for st in sets for s in range(args.num_seeds)
            for c in conditions(len(st["objects"]), args.main_guidance)]
    done = 0
    for st, s, (tag, main, w) in jobs:
        seed = args.seed + s
        out_path = image_path(args, st["name"], tag, seed)
        done += 1
        if out_path.exists() and not args.overwrite:
            continue
        refs = [load_rgb(object_path(args, i, prompts[i])) for i in st["objects"]]
        out, _ = pipe.generate_multi(
            refs, main=main, role_mode="tid", layout="canvas", ref_size=args.ref_size,
            height=args.size, width=args.size, main_t=args.main_t,
            main_guidance=w, main_guidance_min_sigma=args.main_guidance_min_sigma,
            num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
            generator=torch.Generator(device="cuda").manual_seed(seed))
        out.images[0].save(out_path, quality=95)
        print(f"[{done}/{len(jobs)}] {out_path.name}")


# --------------------------------------------------------------------------------------
# sheets
# --------------------------------------------------------------------------------------
def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_sheet(args, st, prompts, metrics_by_image):
    n, T, cap, gap = len(st["objects"]), args.tile, 30, 6
    f = font(12)
    rows = [[(object_path(args, i, prompts[i]), f"input_{k}: {prompts[i][:28]}", None)
             for k, i in enumerate(st["objects"])]]
    for s in range(args.num_seeds):
        seed = args.seed + s
        for w in args.main_guidance:
            row = [(image_path(args, st["name"], "none", seed), f"no main, seed {seed}", None)]
            for k in range(n):
                tag = f"main{k + 1}" + (f"__mg{w:g}" if w != 1.0 else "")
                path = image_path(args, st["name"], tag, seed)
                m = metrics_by_image.get(str(path))
                label = f"main = input_{k}" + (f", w {w:g}" if w != 1.0 else "")
                if m is not None:
                    label += f"\n{'HIT' if m['hit'] else 'miss'} m {m['margin']:+.2f} lift {m['lift_none']:+.2f}"
                row.append((path, label, (0, 140, 0) if m and m["hit"] else (200, 0, 0) if m else None))
            rows.append(row)
    W = gap + (n + 1) * (T + gap)
    H = gap + len(rows) * (T + cap + gap) + 16
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 2), f"{st['name']}  (lora: {args.lora or 'none (base model)'})", fill=(0, 0, 0), font=f)
    for r, row in enumerate(rows):
        y = 16 + gap + r * (T + cap + gap)
        for c, (path, label, frame) in enumerate(row):
            x = gap + c * (T + gap)
            img = Image.open(path).convert("RGB").resize((T, T)) if Path(path).exists() \
                else Image.new("RGB", (T, T), (225, 225, 225))
            canvas.paste(img, (x, y))
            if frame:
                draw.rectangle([x - 2, y - 2, x + T + 1, y + T + 1], outline=frame, width=3)
            draw.multiline_text((x + 1, y + T + 2), label, fill=(0, 0, 0), font=f, spacing=1)
    canvas.save(args.output_dir / f"sheet_{st['name']}.jpeg", quality=88)


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
class ClipEncoder:
    def __init__(self):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.proc = CLIPImageProcessor.from_pretrained(CLIP_REPO, subfolder="image_processor")
        self.model = CLIPVisionModelWithProjection.from_pretrained(
            CLIP_REPO, subfolder="image_encoder", torch_dtype=torch.float16).to("cuda").eval()
        self.cache = {}

    @torch.no_grad()
    def __call__(self, paths):
        todo = [p for p in dict.fromkeys(map(str, paths)) if p not in self.cache]
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            px = self.proc(images=[Image.open(p).convert("RGB") for p in batch], return_tensors="pt").pixel_values
            emb = self.model(pixel_values=px.to("cuda", torch.float16)).image_embeds.float()
            emb = torch.nn.functional.normalize(emb, dim=-1).cpu()
            for p, e in zip(batch, emb):
                self.cache[p] = e
        return torch.stack([self.cache[str(p)] for p in paths])


def compute_metrics(args, sets, prompts):
    enc = ClipEncoder()
    rows = []
    for st in sets:
        n = len(st["objects"])
        inputs = [object_path(args, i, prompts[i]) for i in st["objects"]]
        ein = enc(inputs)
        for s in range(args.num_seeds):
            seed = args.seed + s
            none_path = image_path(args, st["name"], "none", seed)
            if not none_path.exists():
                continue
            cos_none = (enc([none_path]) @ ein.T)[0]
            rows.append({"set": st["name"], "n_inputs": n, "seed": seed, "cond": "none", "main": "", "w": "",
                         "path": str(none_path), "near_copy": bool(cos_none.max() >= args.copy_max),
                         "balance": float(cos_none.min() / cos_none.max()),
                         **{f"cos_in{i}": round(float(cos_none[i]), 4) for i in range(n)}})
            for tag, k, w in conditions(n, args.main_guidance)[1:]:
                path = image_path(args, st["name"], tag, seed)
                if not path.exists():
                    continue
                c = (enc([path]) @ ein.T)[0]
                others = [float(c[i]) for i in range(n) if i != k]
                rows.append({"set": st["name"], "n_inputs": n, "seed": seed, "cond": tag, "main": k, "w": w,
                             "path": str(path), "hit": int(int(c.argmax()) == k),
                             "cos_main": round(float(c[k]), 4), "margin": round(float(c[k]) - max(others), 4),
                             "lift_none": round(float(c[k] - cos_none[k]), 4),
                             "near_copy": bool(c[k] >= args.copy_max),
                             **{f"cos_in{i}": round(float(c[i]), 4) for i in range(n)}})
    return rows


def summarize(args, rows):
    keys = sorted({k for r in rows for k in r})
    with open(args.output_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    summary = {}
    print(f"\n{'inputs':>6} {'w':>5} {'n':>4} {'in_acc':>7} {'chance':>7} {'cos_main':>9} {'margin':>7} "
          f"{'lift_none':>9} {'near':>5} | {'none: near':>10} {'balance':>8}")
    for n in sorted({r["n_inputs"] for r in rows}) + ["all"]:
        sel = [r for r in rows if n == "all" or r["n_inputs"] == n]
        none = [r for r in sel if r["cond"] == "none"]
        for w in args.main_guidance:
            des = [r for r in sel if r["cond"] != "none" and float(r["w"]) == w]
            if not des:
                continue
            s = {"designated": len(des), "input_acc": mean([r["hit"] for r in des]),
                 "chance": mean([1 / r["n_inputs"] for r in des]), "cos_main": mean([r["cos_main"] for r in des]),
                 "margin": mean([r["margin"] for r in des]), "lift_none": mean([r["lift_none"] for r in des]),
                 "near_copy": mean([r["near_copy"] for r in des]),
                 "none_near_copy": mean([r["near_copy"] for r in none]), "none_balance": mean([r["balance"] for r in none])}
            summary[f"{n}_w{w:g}"] = s
            print(f"{str(n):>6} {w:>5g} {s['designated']:>4} {s['input_acc']:>7.2f} {s['chance']:>7.2f} "
                  f"{s['cos_main']:>9.3f} {s['margin']:>+7.3f} {s['lift_none']:>+9.3f} {s['near_copy']:>5.2f} | "
                  f"{s['none_near_copy']:>10.2f} {s['none_balance']:>8.2f}")
    (args.output_dir / "summary.json").write_text(json.dumps(
        {"lora": args.lora, "main_t": args.main_t, "main_guidance": args.main_guidance,
         "main_guidance_min_sigma": args.main_guidance_min_sigma, "summary": summary}, indent=2))
    print("in_acc: the main input is the input most similar to the output (CLIP); margin: cos to the main minus the "
          "best other input;\nlift_none: cos to the main minus that of the no-main output of the same set and seed; "
          "balance (no main): min / max cos over the inputs")


# --------------------------------------------------------------------------------------
# original Inspiration Seeds (2-image grid, released LoRA)
# --------------------------------------------------------------------------------------
ORIG_CONDS = (("orig", False), ("orig_swap", True))  # (tag, reversed order)


def run_original(args, sets, prompts):
    from diffusers import FluxKontextPipeline
    from generate import DEFAULT_PROMPT, create_input_grid, load_lora_weights

    print("Loading FLUX.1 Kontext ...")
    pipe = FluxKontextPipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16).to("cuda")
    generate_objects(pipe, args, prompts)  # base model: before the LoRA is loaded
    load_lora_weights(pipe, args.original_lora)
    (args.output_dir / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(st, s, c) for st in sets for s in range(args.num_seeds) for c in ORIG_CONDS]
    for j, (st, s, (tag, rev)) in enumerate(jobs):
        seed = args.seed + s
        out_path = image_path(args, st["name"], tag, seed)
        if out_path.exists() and not args.overwrite:
            continue
        a, b = (load_rgb(object_path(args, i, prompts[i])) for i in st["objects"])
        grid = create_input_grid(b, a) if rev else create_input_grid(a, b)
        with torch.no_grad():
            image = pipe(image=grid, prompt=DEFAULT_PROMPT, guidance_scale=args.original_guidance_scale,
                         num_inference_steps=args.steps,
                         generator=torch.Generator(device="cuda").manual_seed(seed)).images[0]
        image.save(out_path, quality=95)
        print(f"[{j + 1}/{len(jobs)}] {out_path.name}")
    del pipe
    torch.cuda.empty_cache()


def original_metrics(args, sets, prompts):
    enc = ClipEncoder()
    rows = []
    for st in sets:
        ein = enc([object_path(args, i, prompts[i]) for i in st["objects"]])
        for s in range(args.num_seeds):
            seed = args.seed + s
            for tag, rev in ORIG_CONDS:
                path = image_path(args, st["name"], tag, seed)
                if not path.exists():
                    continue
                c = (enc([path]) @ ein.T)[0]
                top_left = 1 if rev else 0  # set index of the image in the top-left cell
                rows.append({"set": st["name"], "n_inputs": 2, "seed": seed, "cond": tag, "path": str(path),
                             "near_copy": bool(c.max() >= args.copy_max), "balance": float(c.min() / c.max()),
                             "first_dom": int(int(c.argmax()) == top_left),
                             "cos_in0": round(float(c[0]), 4), "cos_in1": round(float(c[1]), 4)})
    with open(args.output_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    out = {}
    print(f"\n{'cond':>10} {'n':>4} {'near_copy':>10} {'balance':>8} {'first_dom':>10} {'max cos':>8}")
    for tag in [t for t, _ in ORIG_CONDS] + ["all"]:
        sel = [r for r in rows if tag == "all" or r["cond"] == tag]
        out[tag] = {"n": len(sel), "near_copy": mean([r["near_copy"] for r in sel]),
                    "balance": mean([r["balance"] for r in sel]), "first_dom": mean([r["first_dom"] for r in sel]),
                    "max_cos": mean([max(r["cos_in0"], r["cos_in1"]) for r in sel])}
        o = out[tag]
        print(f"{tag:>10} {o['n']:>4} {o['near_copy']:>10.2f} {o['balance']:>8.2f} {o['first_dom']:>10.2f} "
              f"{o['max_cos']:>8.3f}")
    (args.output_dir / "summary.json").write_text(json.dumps(
        {"original_lora": args.original_lora, "guidance_scale": args.original_guidance_scale, "summary": out}, indent=2))
    print("near_copy: max cos over the two inputs >= --copy-max; balance: min / max cos; first_dom: the top-left "
          "image dominates (0.5 = no order bias)")
    return {r["path"]: r for r in rows}


def original_sheet(args, st, prompts, by_image):
    T, cap, gap = args.tile, 30, 6
    f = font(12)
    rows = [[(object_path(args, i, prompts[i]), f"input_{k}: {prompts[i][:28]}", None)
             for k, i in enumerate(st["objects"])]]
    for s in range(args.num_seeds):
        seed = args.seed + s
        row = []
        for tag, rev in ORIG_CONDS:
            path = image_path(args, st["name"], tag, seed)
            m = by_image.get(str(path))
            label = f"{'input_1 | input_0' if rev else 'input_0 | input_1'}, seed {seed}"
            if m:
                label += f"\nbal {m['balance']:.2f}{'  COPY' if m['near_copy'] else ''}"
            row.append((path, label, (200, 0, 0) if m and m["near_copy"] else None))
        rows.append(row)
    W, H = gap + 2 * (T + gap), 16 + gap + len(rows) * (T + cap + gap)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 2), f"{st['name']}  (original Inspiration Seeds)", fill=(0, 0, 0), font=f)
    for r, row in enumerate(rows):
        y = 16 + gap + r * (T + cap + gap)
        for c, (path, label, frame) in enumerate(row):
            x = gap + c * (T + gap)
            img = Image.open(path).convert("RGB").resize((T, T)) if Path(path).exists() \
                else Image.new("RGB", (T, T), (225, 225, 225))
            canvas.paste(img, (x, y))
            if frame:
                draw.rectangle([x - 2, y - 2, x + T + 1, y + T + 1], outline=frame, width=3)
            draw.multiline_text((x + 1, y + T + 2), label, fill=(0, 0, 0), font=f, spacing=1)
    canvas.save(args.output_dir / f"sheet_{st['name']}.jpeg", quality=88)


# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = object_prompts(args)
    if args.original:
        args.n_inputs = [2]
        sets = make_sets(args, len(prompts))
        run_original(args, sets, prompts)
        by_image = {} if args.no_metrics else original_metrics(args, sets, prompts)
        for st in sets:
            original_sheet(args, st, prompts, by_image)
        print(f"\nsheets: {args.output_dir}/sheet_*.jpeg; images: {args.output_dir}/images/")
        return
    resolve_main_t(args)
    if len(prompts) < max(args.n_inputs):
        raise ValueError(f"need at least {max(args.n_inputs)} object prompts, got {len(prompts)}")
    sets = make_sets(args, len(prompts))

    print("Loading FLUX.1 Kontext ...")
    pipe = MultiRefKontextPipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16).to("cuda")
    generate_objects(pipe, args, prompts)  # base model: before the LoRA is loaded
    if args.lora:
        print(f"Loading LoRA: {args.lora}")
        pipe.load_lora_weights(args.lora)
    generate_tests(pipe, args, sets, prompts)
    del pipe
    torch.cuda.empty_cache()

    by_image = {}
    if not args.no_metrics:
        rows = compute_metrics(args, sets, prompts)
        summarize(args, rows)
        by_image = {r["path"]: r for r in rows if r["cond"] != "none"}
    for st in sets:
        draw_sheet(args, st, prompts, by_image)
    print(f"\nsheets: {args.output_dir}/sheet_*.jpeg; images: {args.output_dir}/images/")


if __name__ == "__main__":
    main()

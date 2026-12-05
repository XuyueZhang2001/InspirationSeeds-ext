"""
generate_elements.py -- the inputs of Type 4 targets made by generate_targets.py: for all or selected targets, one
element prompt and one element image per concept (object, inspiration, attributes), then the recipe folders in the
decomposition format of generate_concept_sets_v4.py.
Last modified: 2026-11-28

PIPELINE (each step saves its result; a rerun reuses what is done)
  0. Selection   Targets of --out (a generate_targets.py folder): --all, --ids r_0001_a3,r_0002_a3 (or plan ids
                 r_0001) or --ids-file keep.txt (one id per line, e.g. the targets kept after a check). Ids that do
                 not exist are reported; targets not rendered yet are reported but still get their inputs.
  1. Writing     One language-model call per selected recipe (Qwen3-VL-8B): the ELEMENT prompts, v4's instruction
                 unchanged (one reference image per concept that shows only it, 40-70 words each). The writer is
                 told how earlier recipes showed the same values (the last 6, from every element prompt already in
                 this folder and those written in this run on the same GPU) and asked to show something clearly
                 different, so the element images of a value vary.
                 -> _work/prompts.jsonl (the "elements" of each entry), recipes.jsonl (element "prompt" fields)
  2. Rendering   One element image per concept at --input-size (768), seed base+10+k as in v4, so an element image
                 is the same whatever the selection; the same generator as the targets (_work/renderer.json).
                 -> ideas/r_0001/<category>.jpeg
  3. Folders     Per selected recipe, as v4: r_0001_a3/input_k.jpeg (object, inspiration, A, B, C), groups.json and
                 recipe.json, read unchanged by score_sweep.py and build_dataset.py; review pages
                 _review/sets_XX.jpeg (target + inputs).

DRY RUN (--dry-run): element prompts for the first 3 selected recipes (saved, reused later), printed, then a
benchmark: their first 3 element images are rendered (kept) and the last two timed, with the estimated time.

MULTIPLE GPUS (--gpus 0,1,2,3): writing and rendering are split over one worker process per GPU.

USAGE
  python generate_elements.py --out output/concepts/targets_a3 --all --dry-run
  python generate_elements.py --out output/concepts/targets_a3 --all --gpus 0,1,2,3
  python generate_elements.py --out output/concepts/targets_a3 --ids-file keep.txt --gpus 0,1,2,3
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

import concepts_common as cc

SCRIPT = "generate_elements.py"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Element prompts, element images and recipe folders for Type 4 targets")
    p.add_argument("--out", type=Path, required=True, help="A generate_targets.py output folder")
    p.add_argument("--vocab", type=Path, default=None, help="Default: the vocabulary of the targets run")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help="Every recipe of the folder")
    which.add_argument("--ids", help="Comma-separated recipe ids (r_0001_a3) or plan ids (r_0001)")
    which.add_argument("--ids-file", type=Path, help="A text file with one recipe or plan id per line")
    g = p.add_argument_group("modes")
    g.add_argument("--dry-run", action="store_true", help="Element prompts of 3 recipes, then a 3-image benchmark")
    g.add_argument("--no-benchmark", action="store_true", help="Dry run without the benchmark")
    g.add_argument("--rewrite-elements", action="store_true", help="Write the element prompts of the selection again")
    g.add_argument("--input-size", type=int, default=768, help="Size of the element images (inputs)")
    cc.add_hardware_args(p)
    return cc.finish_hardware_args(p.parse_args(argv))


def element_key(plan, args):
    """What the element prompts of a plan depend on: reused only when all of it is unchanged."""
    return json.dumps([[e["name"] for e in plan["elements"]], cc.WRITER_VERSION, args.writer_model])


def select(recipes, args):
    """The selected recipes, in folder order."""
    if args.all:
        return list(recipes)
    wanted = (args.ids.split(",") if args.ids else args.ids_file.read_text().split())
    wanted = [w.strip() for w in wanted if w.strip()]
    by_recipe = {r["id"]: r for r in recipes}
    by_plan = {r["idea_id"]: r for r in recipes}
    unknown = [w for w in wanted if w not in by_recipe and w not in by_plan]
    if unknown:
        print(f"[note] {len(unknown)} unknown id(s) skipped, e.g. {unknown[:5]}")
    chosen = {(by_recipe.get(w) or by_plan[w])["id"] for w in wanted if w not in unknown}
    return [r for r in recipes if r["id"] in chosen]


# ---------------------------------------------------------------------------------------------------------------
# step 1: writing (per-GPU job)
# ---------------------------------------------------------------------------------------------------------------
def job_write(args, shard, n_shards, gpu):
    """Writes the element prompts of this shard's plans listed in _work/todo_elements.json."""
    work = args.out / "_work"
    plans = {p["id"]: p for p in cc.read_jsonl(work / "plans.jsonl")}
    todo = json.loads((work / "todo_elements.json").read_text())[shard::n_shards]
    out_path = work / f"elements_{shard}.jsonl"
    written = cc.read_jsonl(out_path)
    done = {x["id"] for x in written}
    todo = [i for i in todo if i not in done]
    if not todo:
        return
    history = defaultdict(list)  # (category, value) -> snippets of earlier element prompts, in plan order
    saved = {x["id"]: x for x in cc.read_jsonl(work / "prompts.jsonl")}
    exclude = set(json.loads((work / "todo_elements.json").read_text())) if args.rewrite_elements else set()
    for plan_id, p in plans.items():
        elements = saved.get(plan_id, {}).get("elements") or {}
        if plan_id not in exclude:
            for e in p["elements"]:
                if e["category"] in elements:
                    history[e["category"], e["name"]].append(cc.snippet(elements[e["category"]]))
    for x in written:
        for e in plans[x["id"]]["elements"]:
            history[e["category"], e["name"]].append(cc.snippet(x["elements"][e["category"]]))
    writer = cc.LanguageModel(args.writer_model)
    with open(out_path, "a") as f:
        for plan_id in tqdm(todo, desc=f"[gpu {gpu}] writing", unit="recipe", position=shard):
            p = plans[plan_id]
            elements, ok = cc.write_elements(p["elements"], writer, history, seed=p["seed_base"] + 70)
            f.write(json.dumps({"id": plan_id, "elements": elements, "element_key": element_key(p, args), "ok": ok},
                               ensure_ascii=False) + "\n")
            f.flush()
            for e in p["elements"]:
                history[e["category"], e["name"]].append(cc.snippet(elements[e["category"]]))
    del writer
    cc.release_gpu()


# ---------------------------------------------------------------------------------------------------------------
# step 2: rendering (per-GPU job)
# ---------------------------------------------------------------------------------------------------------------
def render_tasks(args, recipes):
    """(path, prompt, seed) of every element image of these recipes that does not exist yet."""
    return [(cc.element_path(args.out, r["idea_id"], e["category"]), e["prompt"], e["seed"])
            for r in recipes for e in r["elements"] if not cc.element_path(args.out, r["idea_id"], e["category"]).exists()]


def job_render(args, shard, n_shards, gpu):
    """Renders the element images of this shard's recipes listed in _work/todo_render_elements.json."""
    recipes = {r["id"]: r for r in cc.read_jsonl(args.out / "recipes.jsonl")}
    ids = json.loads((args.out / "_work" / "todo_render_elements.json").read_text())[shard::n_shards]
    todo = render_tasks(args, [recipes[i] for i in ids])
    if not todo:
        return
    render = cc.Renderer(args)
    for path, prompt, seed in tqdm(todo, desc=f"[gpu {gpu}] rendering", unit="img", position=shard):
        path.parent.mkdir(parents=True, exist_ok=True)
        render(prompt, args.input_size, seed).convert("RGB").save(path, quality=95)


JOBS = {"write": job_write, "render": job_render}


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------
def update_recipes(out: Path, prompts):
    """Fills the element "prompt" fields of every recipe whose plan has element prompts; returns the recipes."""
    recipes = cc.read_jsonl(out / "recipes.jsonl")
    for r in recipes:
        entry = prompts.get(r["idea_id"], {})
        elements = entry.get("elements") or {}
        for e in r["elements"]:
            e["prompt"] = elements.get(e["category"])
        r["failed"] = entry.get("failed", r["failed"])
    cc.write_jsonl(out / "recipes.jsonl", recipes)
    return recipes


def main():
    args = parse_args()
    work = args.out / "_work"
    if not (work / "run.json").exists() or not (args.out / "recipes.jsonl").exists():
        raise SystemExit(f"{args.out} is not a generate_targets.py output folder (no _work/run.json, recipes.jsonl)")
    if args.worker:  # a per-GPU worker started by run_job
        JOBS[args.worker](args, args.shard, args.num_shards, os.environ.get("CUDA_VISIBLE_DEVICES", "?"))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_list[0]
    run = json.loads((work / "run.json").read_text())
    if args.vocab and cc.file_hash(args.vocab) != run["vocab"]:
        raise SystemExit(f"{args.vocab} is not the vocabulary of the targets run (_work/run.json)")
    plans = {p["id"]: p for p in cc.read_jsonl(work / "plans.jsonl")}
    prompts = {x["id"]: x for x in cc.read_jsonl(work / "prompts.jsonl")}
    recipes = cc.read_jsonl(args.out / "recipes.jsonl")

    # ---- step 0: selection ----
    chosen = select(recipes, args)
    if not chosen:
        raise SystemExit("no recipe selected")
    not_rendered = [r["id"] for r in chosen if not cc.target_path(args.out, r["id"]).exists()]
    print(f"step 0: {len(chosen)} of {len(recipes)} recipe(s) selected"
          + (f"; {len(not_rendered)} target(s) not rendered yet (e.g. {not_rendered[:3]})" if not_rendered else ""))

    # ---- step 1: element prompts ----
    def has_elements(plan_id):
        entry = prompts.get(plan_id, {})
        return bool(entry.get("elements")) and entry.get("element_key") == element_key(plans[plan_id], args)

    todo = [r["idea_id"] for r in chosen if args.rewrite_elements or not has_elements(r["idea_id"])]
    if args.dry_run:
        todo = todo[:3]
    t0 = time.time()
    if todo:
        print(f"step 1: writing the element prompts of {len(todo)} recipe(s) "
              f"({sum(1 for r in chosen if has_elements(r['idea_id']))} reused)")
        for old in work.glob("elements_*.jsonl"):  # shards of an interrupted run: keep what still matches
            cc.write_jsonl(old, [x for x in cc.read_jsonl(old)
                                 if x["id"] in plans and x["element_key"] == element_key(plans[x["id"]], args)])
        (work / "todo_elements.json").write_text(json.dumps(todo))
        cc.run_job(args, "write", JOBS, __file__)
        for shard_file in sorted(work.glob("elements_*.jsonl")):
            for x in cc.read_jsonl(shard_file):
                entry = prompts[x["id"]]
                entry["elements"], entry["element_key"] = x["elements"], x["element_key"]
                entry["failed"] = [f for f in entry["failed"] if f != "elements"] + ([] if x["ok"] else ["elements"])
            shard_file.unlink()
        cc.write_jsonl(work / "prompts.jsonl", [prompts[p] for p in plans if p in prompts])
    write_seconds = time.time() - t0
    recipes = update_recipes(args.out, prompts)
    by_id = {r["id"]: r for r in recipes}
    chosen = [by_id[r["id"]] for r in chosen]
    ready = [r for r in chosen if all(e["prompt"] for e in r["elements"])]
    n_images = sum(len(r["elements"]) for r in ready)
    n_failed = sum(1 for r in ready if "elements" in r["failed"])
    if n_failed:
        print(f"[note] {n_failed} recipe(s) used a template for the element prompts (unreadable answers): 'failed'")
    if todo:
        print(f"writing: {write_seconds / 60:.1f} min for {len(todo)} recipe(s) on {len(args.gpu_list)} GPU(s) = "
              f"{write_seconds * len(args.gpu_list) / len(todo):.1f} s per recipe per GPU")

    if args.dry_run:
        for r in ready[:3]:
            print(f"\n{r['id']}  [{r['kind']}]  idea \"{r['idea']}\"")
            for e in r["elements"]:
                print(f"  {e['category']:12s} {e['value']}: {e['prompt']}")
        sec = args.sec_per_image or (None if args.no_benchmark else benchmark(args, ready))
        total = sum(len(r["elements"]) for r in chosen)
        print_estimate(args, total, sec)
        return

    # ---- step 2: element images ----
    missing = [r["id"] for r in chosen if r not in ready]
    if missing:
        raise SystemExit(f"no element prompts for {len(missing)} recipe(s) (e.g. {missing[:3]}); rerun to resume")
    print_estimate(args, len(render_tasks(args, chosen)), args.sec_per_image)
    cc.check_renderer(args)
    (work / "todo_render_elements.json").write_text(json.dumps([r["id"] for r in chosen]))
    cc.run_job(args, "render", JOBS, __file__)

    # ---- step 3: recipe folders and review ----
    for r in chosen:
        cc.write_folder(r, args.out, SCRIPT)
    pages = cc.draw_set_pages(chosen, args.out, args.rows)
    print(f"done: {n_images} element images in {args.out / 'ideas'}, {len(chosen)} recipe folders "
          f"{args.out}/r_*_a*, review {pages}/sets_*.jpeg")


def benchmark(args, recipes, count=3):
    """Renders the first `count` element images (kept: the real run skips them) and times all but the first
    (warm-up). Returns seconds per image on one GPU."""
    cc.check_renderer(args)
    render = cc.Renderer(args)
    print(f"\nbenchmark: {render.description}")
    times = []
    for path, prompt, seed in tqdm(render_tasks(args, recipes)[:count], desc="benchmark", unit="img"):
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        render(prompt, args.input_size, seed).convert("RGB").save(path, quality=95)
        times.append(time.time() - t0)
    del render
    cc.release_gpu()
    if not times:
        return None
    timed = times[1:] or times
    sec = sum(timed) / len(timed)
    print(f"benchmark: {sec:.1f} s per {args.input_size} px image (first, warm-up {times[0]:.1f} s)")
    return sec


def print_estimate(args, n_images, sec_per_image):
    if sec_per_image:
        hours = n_images * sec_per_image / len(args.gpu_list) / 3600
        print(f"rendering: {n_images} element images x {sec_per_image:.1f} s / {len(args.gpu_list)} GPU(s) = about "
              f"{hours:.1f} h")
    else:
        print(f"rendering: {n_images} element images; the progress bars show the speed")


if __name__ == "__main__":
    main()
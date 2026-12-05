"""
generate_targets.py -- Type 4 target images: a curated abstract idea + sampled concepts -> one combination image.
The element prompts and element images (the training inputs) are made later, for all or selected targets, by
generate_elements.py; together the two scripts give the output folder of generate_concept_sets_v4.py.
Last modified: 2026-11-28

PIPELINE (each step saves its result; a rerun reuses what is done)
  0. Idea pool  The ideas of --idea-seeds (ideas_10kinds.json: 10 kinds x 30 = 300 hand-checked ideas) are used
                directly, no language model. They are numbered s_001 ... s_300, taking the kinds in turn (s_001 the
                first transformation idea, s_002 the first cycle idea, ...). Each idea is used --uses times (6), so
                300 x 6 = 1800 plans r_0001 ... r_1800, ordered use by use (all ideas once, then all again, ...):
                any first part of the list covers the kinds evenly.
                -> ideas.jsonl (one row per plan: id, idea, kind, seed_idea_id, use)
  1. Sampling   Per plan: one object and one inspiration (always), then --attributes a (3) attributes from the five
                sampled categories (geometry, lighting, color, material, environment), each from a different
                category. Every choice takes the least used option so far; among equally used options:
                  - objects and inspirations not yet used with this idea come first (its 6 plans meet different
                    objects and inspirations), then object + inspiration pairs not used before,
                  - then --seed decides at random.
                All plans are sampled even when --targets limits the run, so a part is always the same part of
                the full design. At 1800 plans, a = 3, 130 objects: each object 13-14 times, each inspiration 18,
                each attribute category in 1080 targets, each attribute value 27 times.
                -> _work/plans.jsonl, _review/balance.json
  2. Writing    One language-model call per plan (Qwen3-VL-8B): the EXPANDED prompt, v4's instruction unchanged
                (170-200 words for a = 3; the environment attribute sets the background, else a plain neutral one;
                "photorealistic" unless the color attribute is a painting medium).
                -> _work/prompts.jsonl (element prompts left empty for generate_elements.py)
  3. Recipes    One recipe per plan, r_0001_a3, with v4's fields (element prompts null until generate_elements.py).
                -> recipes.jsonl
  4. Rendering  One target per recipe at --target-size (1024). The negative prompt is v4's (only acts with CFG > 1).
                -> sources/r_0001_a3.jpeg, review pages _review/targets_XX.jpeg (target, idea, concepts, prompt)

DRY RUN (--dry-run): steps 0-3 for the plans of this run (--targets N: the first N), examples, then a benchmark: the
first 3 targets are rendered (kept, not rendered again) and the last two timed, with the estimated rendering time.

MULTIPLE GPUS (--gpus 0,1,2,3): writing and rendering are split over one worker process per GPU.

SAME FOLDER, SAME DESIGN: --idea-seeds, --vocab, --uses, --attributes and --seed are recorded in _work/run.json; a
rerun with other values is refused (use another --out), so saved prompts and images always match the plans.

USAGE
  python generate_targets.py --targets 10 --dry-run                          # try the prompts, see the speed
  python generate_targets.py --gpus 0,1,2,3                                  # all 1800 targets
  python generate_elements.py --out output/concepts/targets_a3 --all --gpus 0,1,2,3   # then: the inputs
"""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

import concepts_common as cc

SCRIPT = "generate_targets.py"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Type 4 targets: curated idea + sampled concepts, rendered with Qwen-Image")
    g = p.add_argument_group("dataset")
    g.add_argument("--idea-seeds", type=Path, default=Path("ideas_10kinds.json"), help="The curated ideas (by kind)")
    g.add_argument("--vocab", type=Path, default=Path("concept_vocab_v4b.json"))
    g.add_argument("--out", type=Path, default=Path("output/concepts/targets_a3"))
    g.add_argument("--uses", type=int, default=6, help="How many plans (concept sets) each idea gets")
    g.add_argument("--attributes", type=int, default=3, help="Attributes per target, 0-5 (beyond object and "
                                                             "inspiration)")
    g.add_argument("--targets", type=int, default=None, help="Run only the first N plans (default: all)")
    g.add_argument("--seed", type=int, default=1, help="Seed of sampling ties, writing and rendering")
    g = p.add_argument_group("modes")
    g.add_argument("--dry-run", action="store_true", help="Plans, prompts and checks; then a 3-image benchmark")
    g.add_argument("--no-benchmark", action="store_true", help="Dry run without the benchmark")
    g.add_argument("--rewrite-prompts", action="store_true", help="Write the prompts again (ignore saved ones)")
    g.add_argument("--target-size", type=int, default=1024, help="Size of the target images")
    cc.add_hardware_args(p)
    args = cc.finish_hardware_args(p.parse_args(argv))
    if not 0 <= args.attributes <= 5:
        p.error("--attributes must be 0-5 (there are five sampled categories)")
    if args.uses < 1:
        p.error("--uses must be >= 1")
    return args


# ---------------------------------------------------------------------------------------------------------------
# step 0: the idea pool
# ---------------------------------------------------------------------------------------------------------------
def idea_pool(path: Path):
    """The curated ideas as [{"seed_idea_id": "s_001", "kind": ..., "idea": ...}], taking the kinds in turn."""
    seeds = json.loads(Path(path).read_text())["seeds"]
    kinds = list(seeds)
    order = [(kind, seeds[kind][i]) for i in range(max(map(len, seeds.values()))) for kind in kinds
             if i < len(seeds[kind])]
    texts = [t for _, t in order]
    if len(set(texts)) != len(texts):
        raise SystemExit(f"{path}: an idea appears twice")
    width = max(3, len(str(len(order))))
    return [{"seed_idea_id": f"s_{i + 1:0{width}d}", "kind": k, "idea": t} for i, (k, t) in enumerate(order)]


def plan_list(pool, uses):
    """One entry per plan, use by use: [{"id": "r_0001", "idea", "kind", "seed_idea_id", "use"}]."""
    total = len(pool) * uses
    width = max(4, len(str(total)))
    rows = [dict(idea, use=u + 1) for u in range(uses) for idea in pool]
    return [{"id": f"r_{i + 1:0{width}d}", **{k: r[k] for k in ("idea", "kind", "seed_idea_id", "use")}}
            for i, r in enumerate(rows)]


# ---------------------------------------------------------------------------------------------------------------
# step 1: balanced sampling
# ---------------------------------------------------------------------------------------------------------------
def sample_plans(vocab, ideas, attributes, seed):
    """Adds to every idea entry its elements (object, inspiration, attributes A, B, ...) and seed_base."""
    rng, used = random.Random(seed), Counter()
    sampled = vocab["sampled"]
    objects, inspirations = cc.values_of(vocab, "object"), cc.values_of(vocab, "inspiration")
    values = {c: cc.values_of(vocab, c) for c in sampled}
    plans = []
    for i, idea in enumerate(ideas):
        sid = idea["seed_idea_id"]
        obj = cc.least(rng, objects, lambda v: (used["value", "object", v["name"]],
                                                used["idea-object", sid, v["name"]]))
        insp = cc.least(rng, inspirations, lambda v: (used["value", "inspiration", v["name"]],
                                                      used["idea-inspiration", sid, v["name"]],
                                                      used["pair", obj["name"], v["name"]]))
        attrs = []
        for _ in range(attributes):
            taken = {a["category"] for a in attrs}
            category = cc.least(rng, [c for c in sampled if c not in taken], lambda c: used["category", c])
            value = cc.least(rng, values[category], lambda v: used["value", category, v["name"]])
            used["category", category] += 1
            used["value", category, value["name"]] += 1
            attrs.append(value)
        used["value", "object", obj["name"]] += 1
        used["value", "inspiration", insp["name"]] += 1
        used["idea-object", sid, obj["name"]] += 1
        used["idea-inspiration", sid, insp["name"]] += 1
        used["pair", obj["name"], insp["name"]] += 1
        base = seed * 10_000_000 + i * 100  # seeds of this plan: base+a target, base+10+k elements, base+50.. writing
        plans.append(dict(idea, elements=[obj, insp] + attrs, seed_base=base))
    return plans


def balance_report(plans, vocab):
    """How evenly objects, inspirations, categories, values, groups and kinds appear in the targets."""
    uses, cats, groups = Counter(), Counter(), Counter()
    for p in plans:
        for e in p["elements"]:
            uses[e["category"], e["name"]] += 1
            cats[e["category"]] += 1
            groups[e["category"], e["group"]] += 1
    pairs = Counter((p["elements"][0]["name"], p["elements"][1]["name"]) for p in plans)
    idea_obj = Counter((p["seed_idea_id"], p["elements"][0]["name"]) for p in plans)
    idea_insp = Counter((p["seed_idea_id"], p["elements"][1]["name"]) for p in plans)
    report = {"targets": len(plans), "targets per kind": dict(Counter(p["kind"] for p in plans)),
              "plans per idea (min, max)": [min(Counter(p["seed_idea_id"] for p in plans).values()),
                                            max(Counter(p["seed_idea_id"] for p in plans).values())],
              "target appearances per category": dict(cats),
              "repeated object+inspiration pairs": sum(1 for c in pairs.values() if c > 1),
              "object repeated within an idea": sum(1 for c in idea_obj.values() if c > 1),
              "inspiration repeated within an idea": sum(1 for c in idea_insp.values() if c > 1),
              "categories": {}}
    for c in vocab["categories"]:
        counts = [uses[c, v["name"]] for v in cc.values_of(vocab, c)]
        report["categories"][c] = {
            "values used": f"{sum(1 for x in counts if x)}/{len(counts)}",
            "target appearances per value (min, mean, max)": [min(counts), round(sum(counts) / len(counts), 1),
                                                              max(counts)],
            "share per group": {g: groups[c, g] for g in vocab["categories"][c]["groups"]}}
    return report


# ---------------------------------------------------------------------------------------------------------------
# step 2: writing (per-GPU job)
# ---------------------------------------------------------------------------------------------------------------
def prompt_key(plan, args):
    """What the expanded prompt of a plan depends on: reused only when all of it is unchanged."""
    return json.dumps([plan["idea"], [e["name"] for e in plan["elements"]], args.attributes, cc.WRITER_VERSION,
                       args.writer_model])


def job_write(args, shard, n_shards, gpu):
    """Writes the expanded prompts of this shard's plans listed in _work/todo_write.json."""
    vocab = cc.load_vocab(args.vocab)
    work = args.out / "_work"
    plans = {p["id"]: p for p in cc.read_jsonl(work / "plans.jsonl")}
    todo = json.loads((work / "todo_write.json").read_text())[shard::n_shards]
    out_path = work / f"prompts_{shard}.jsonl"
    done = {x["id"] for x in cc.read_jsonl(out_path)}
    todo = [i for i in todo if i not in done]
    if not todo:
        return
    writer = cc.LanguageModel(args.writer_model)
    with open(out_path, "a") as f:
        for plan_id in tqdm(todo, desc=f"[gpu {gpu}] writing", unit="prompt", position=shard):
            p = plans[plan_id]
            text, ok = cc.write_expanded(p["idea"], p["elements"], writer, vocab, seed=p["seed_base"] + 50 + args.attributes)
            entry = {"id": plan_id, "key": prompt_key(p, args), "expanded": {str(args.attributes): text},
                     "elements": {}, "writer": f"llm:{args.writer_model}:v{cc.WRITER_VERSION}",
                     "failed": [] if ok else [f"expanded a{args.attributes}"]}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
    del writer
    cc.release_gpu()


# ---------------------------------------------------------------------------------------------------------------
# step 4: rendering (per-GPU job)
# ---------------------------------------------------------------------------------------------------------------
def job_render(args, shard, n_shards, gpu):
    """Renders this shard's targets listed in _work/todo_render.json."""
    recipes = {r["id"]: r for r in cc.read_jsonl(args.out / "recipes.jsonl")}
    ids = json.loads((args.out / "_work" / "todo_render.json").read_text())[shard::n_shards]
    todo = [recipes[i] for i in ids if not cc.target_path(args.out, i).exists()]
    if not todo:
        return
    render = cc.Renderer(args)
    for r in tqdm(todo, desc=f"[gpu {gpu}] rendering", unit="img", position=shard):
        path = cc.target_path(args.out, r["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        render(r["expanded_prompt"], args.target_size, r["seed"], r["negative_prompt"]).convert("RGB").save(
            path, quality=95)


JOBS = {"write": job_write, "render": job_render}


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------
def check_run(args):
    """One design per output folder (see the docstring)."""
    path = args.out / "_work" / "run.json"
    now = {"idea_seeds": cc.file_hash(args.idea_seeds), "vocab": cc.file_hash(args.vocab), "uses": args.uses,
           "attributes": args.attributes, "seed": args.seed}
    if path.exists() and json.loads(path.read_text()) != now:
        raise SystemExit(f"{args.out} holds another design {json.loads(path.read_text())}; now {now}: "
                         f"use another --out")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(now, indent=1))


def recipe_of(plan, entry, args):
    """The recipe of a plan in v4's format, with the element prompts made so far by generate_elements.py."""
    a = args.attributes
    elements = entry.get("elements") or {}
    return {
        "id": f"{plan['id']}_a{a}", "idea_id": plan["id"], "attributes": a, "n_inputs": a + 2,
        "idea": plan["idea"], "kind": plan["kind"], "seed_idea_id": plan["seed_idea_id"], "use": plan["use"],
        "seed": plan["seed_base"] + a, "generator": args.generator, "model": args.model,
        "negative_prompt": cc.negative_prompt(plan["elements"]),
        "elements": [{"category": e["category"], "group": e["group"], "value": e["name"],
                      "definition": e["definition"], "prompt": elements.get(e["category"]),
                      "seed": plan["seed_base"] + 10 + k} for k, e in enumerate(plan["elements"])],
        "expanded_prompt": entry["expanded"][str(a)], "writer": entry["writer"], "failed": entry["failed"]}


def main():
    args = parse_args()
    if args.worker:  # a per-GPU worker started by run_job
        JOBS[args.worker](args, args.shard, args.num_shards, os.environ.get("CUDA_VISIBLE_DEVICES", "?"))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_list[0]
    vocab = cc.load_vocab(args.vocab)
    work, review = args.out / "_work", args.out / "_review"
    work.mkdir(parents=True, exist_ok=True)
    review.mkdir(exist_ok=True)
    check_run(args)

    # ---- step 0 and 1: idea pool, plans (always all of them) ----
    pool = idea_pool(args.idea_seeds)
    plans = sample_plans(vocab, plan_list(pool, args.uses), args.attributes, args.seed)
    cc.write_jsonl(args.out / "ideas.jsonl", [{k: p[k] for k in ("id", "idea", "kind", "seed_idea_id", "use")}
                                             for p in plans])
    cc.write_jsonl(work / "plans.jsonl", plans)
    balance = balance_report(plans, vocab)
    (review / "balance.json").write_text(json.dumps(balance, indent=1))
    run = plans[:args.targets] if args.targets else plans
    print(f"step 0-1: {len(pool)} ideas x {args.uses} uses = {len(plans)} plans "
          f"(object + inspiration + {args.attributes} attributes); this run: {len(run)}")

    # ---- step 2: expanded prompts (saved ones reused when nothing they depend on changed) ----
    saved = {} if args.rewrite_prompts else {x["id"]: x for x in cc.read_jsonl(work / "prompts.jsonl")}
    prompts = {i: x for i, x in saved.items()}
    by_id = {p["id"]: p for p in plans}
    todo = [p["id"] for p in run if not (p["id"] in saved and saved[p["id"]]["key"] == prompt_key(p, args))]
    t0 = time.time()
    if todo:
        print(f"step 2: writing {len(todo)} expanded prompt(s) ({len(run) - len(todo)} reused)")
        for old in work.glob("prompts_*.jsonl"):  # shards of an interrupted run: keep what still matches
            cc.write_jsonl(old, [x for x in cc.read_jsonl(old)
                                 if x["id"] in by_id and x["key"] == prompt_key(by_id[x["id"]], args)])
        (work / "todo_write.json").write_text(json.dumps(todo))
        cc.run_job(args, "write", JOBS, __file__)
        for shard_file in sorted(work.glob("prompts_*.jsonl")):
            for x in cc.read_jsonl(shard_file):
                prompts[x["id"]] = x
            shard_file.unlink()
        cc.write_jsonl(work / "prompts.jsonl", [prompts[p["id"]] for p in plans if p["id"] in prompts])
    write_seconds = time.time() - t0
    missing = [p["id"] for p in run if p["id"] not in prompts]
    if missing:
        raise SystemExit(f"no prompts for {len(missing)} plan(s) (e.g. {missing[:3]}); rerun to resume")

    # ---- step 3: recipes.jsonl (every plan with a prompt, element prompts kept if already written) ----
    recipes = [recipe_of(p, prompts[p["id"]], args) for p in plans if p["id"] in prompts]
    cc.write_jsonl(args.out / "recipes.jsonl", recipes)
    run_recipes = [r for r in recipes if r["idea_id"] in {p["id"] for p in run}]

    # ---- summary ----
    print(f"recipes: {len(recipes)} in {args.out / 'recipes.jsonl'} (balance of all {len(plans)} plans in "
          f"{review / 'balance.json'})")
    for c, b in balance["categories"].items():
        print(f"  {c:12s} values used {b['values used']:>7s}, target appearances per value (min, mean, max) "
              f"{b['target appearances per value (min, mean, max)']}")
    for k in ("targets per kind", "target appearances per category", "repeated object+inspiration pairs",
              "object repeated within an idea", "inspiration repeated within an idea"):
        print(f"  {k}: {balance[k]}")
    n_failed = sum(1 for r in run_recipes if r["failed"])
    if n_failed:
        print(f"[note] {n_failed} recipe(s) used a template for the expanded prompt (unreadable answers): 'failed'")
    if todo:
        print(f"writing: {write_seconds / 60:.1f} min for {len(todo)} prompt(s) on {len(args.gpu_list)} GPU(s) = "
              f"{write_seconds * len(args.gpu_list) / len(todo):.1f} s per prompt per GPU")
    if args.dry_run:
        for r in run_recipes[:3]:
            print(f"\n{r['id']}  [{r['kind']}]  idea \"{r['idea']}\"  ({cc.word_count(r['expanded_prompt'])} words)")
            print("  concepts: " + "; ".join(f"{e['category']}: {e['value']}" for e in r["elements"]))
            print(f"  {r['expanded_prompt']}")
        sec = args.sec_per_image or (None if args.no_benchmark else benchmark(args, run_recipes))
        print_estimate(args, len(run_recipes), sec)
        return

    # ---- step 4: rendering ----
    print_estimate(args, len(run_recipes), args.sec_per_image)
    cc.check_renderer(args)
    (work / "todo_render.json").write_text(json.dumps([r["id"] for r in run_recipes]))
    cc.run_job(args, "render", JOBS, __file__)
    pages = cc.draw_target_pages(run_recipes, args.out, args.rows)
    print(f"done: {len(run_recipes)} targets in {args.out / 'sources'}, review {pages}/targets_*.jpeg; "
          f"inputs: python generate_elements.py --out {args.out} --all")


def benchmark(args, recipes, count=3):
    """Renders the first `count` targets (kept: the real run skips them) and times all but the first (warm-up).
    Returns seconds per image on one GPU."""
    cc.check_renderer(args)
    render = cc.Renderer(args)
    print(f"\nbenchmark: {render.description}")
    times = []
    for r in tqdm(recipes[:count], desc="benchmark", unit="img"):
        path = cc.target_path(args.out, r["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        render(r["expanded_prompt"], args.target_size, r["seed"], r["negative_prompt"]).convert("RGB").save(
            path, quality=95)
        times.append(time.time() - t0)
    del render
    cc.release_gpu()
    timed = times[1:] or times
    sec = sum(timed) / len(timed)
    print(f"benchmark: {sec:.1f} s per {args.target_size} px image (first, warm-up {times[0]:.1f} s)")
    return sec


def print_estimate(args, n_targets, sec_per_image):
    if sec_per_image:
        hours = n_targets * sec_per_image / len(args.gpu_list) / 3600
        print(f"rendering: {n_targets} targets x {sec_per_image:.1f} s / {len(args.gpu_list)} GPU(s) = about "
              f"{hours:.1f} h")
    else:
        print(f"rendering: {n_targets} targets; the progress bars show the speed")


if __name__ == "__main__":
    main()
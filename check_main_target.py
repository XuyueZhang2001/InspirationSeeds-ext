"""check_main_target.py -- how well does each designated target actually follow its main input?

A designated training sample says "the main input is k, the target is T". If T does not resemble
input k more than the other inputs (e.g. the main input shows an object that is not in the source,
such as an animal produced by decoding a material / texture concept, and T only took its texture),
the sample teaches the model that the main can be ignored. This script measures that for every
picked target and shows the worst cases, so the size of the problem can be judged.

Per picked target T of main k (from the cached CLIP / DINOv2 measurements of score_synth.py,
<synth dir>/target_measure.json, no model is loaded):
    clip_main     CLIP(T, input_k)
    clip_margin   CLIP(T, input_k) - max_{i != k} CLIP(T, input_i)   < 0: T is closer to another input
    dino_main     DINO(T, input_k)                                     structure / shape
    dino_margin   DINO(T, input_k) - max_{i != k} DINO(T, input_i)
    closeness     CLIP(input_k, recon)       low: the main input is far from the source (e.g. an
                                             object that the source does not contain)
    own_type      concept type of the main input (score_synth.py picks.csv), split (train / val)

Optional --eval: copy.csv files of eval_multiref.py; the per-sample results (target_hit, input_hit,
cos_main, cos_target) are joined to the val samples and summarized by clip_margin bin.

Output (--out)
    main_target.csv                 one line per designated sample with all metrics
    sheet_<sort>_XX.jpeg            worst samples first (lowest --sort value): main input (red),
                                    target (green), recon, the other inputs, with the metrics

Usage (from the repo root)
    python check_main_target.py --review-dir data/selection_v2/review --data-dir data/multiref_v2 \\
        --synth-root data/synth_v2 --eval "runs/v4_full*/checkpoint-*/eval*/copy.csv" \\
        --out outputs/main_target_check
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN, RED, BLACK, GRAY = (0, 140, 0), (200, 0, 0), (0, 0, 0), (120, 120, 120)


def parse_args():
    p = argparse.ArgumentParser(description="Consistency of designated targets with their main input")
    p.add_argument("--review-dir", type=Path, required=True, help="Exported review folders (info.json per folder)")
    p.add_argument("--data-dir", type=Path, default=None, help="Dataset of build_dataset.py, for the split column")
    p.add_argument("--synth-root", type=Path, default=None, help="score_synth.py synth root, for _review/picks.csv")
    p.add_argument("--eval", default=None, help="Glob of eval_multiref.py copy.csv files (quote it)")
    p.add_argument("--out", type=Path, default=Path("outputs/main_target_check"))
    p.add_argument("--sort", nargs="+", default=["clip_margin", "dino_margin", "closeness"],
                   help="Metrics to draw sheets for (worst = lowest first)")
    p.add_argument("--sheet-rows", type=int, default=20, help="Samples per sheet")
    p.add_argument("--sheets", type=int, default=3, help="Sheets per sort metric")
    p.add_argument("--tile", type=int, default=160)
    return p.parse_args()


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def read_splits(data_dir):
    """{sample id: split} of the designated samples."""
    out = {}
    if data_dir is None:
        return out
    for split in ("train", "val"):
        f = data_dir / f"{split}.jsonl"
        if f.exists():
            for line in open(f):
                r = json.loads(line)
                if r.get("main") is not None:
                    out[r["id"]] = split
    return out


def read_own_types(synth_root):
    """{(review folder name, main): own_type} from score_synth.py picks.csv."""
    out = {}
    if synth_root is None:
        return out
    f = synth_root / "_review" / "picks.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            out[(r["folder"], int(r["main"]))] = r.get("own_type") or "unknown"
    return out


def margin(values, k):
    others = [v for i, v in enumerate(values) if i != k]
    return values[k] - max(others) if others else None


def collect(args):
    splits, own_types = read_splits(args.data_dir), read_own_types(args.synth_root)
    rows, missing = [], 0
    for info_path in sorted(args.review_dir.glob("*/info.json")):
        info = load_json(info_path)
        if not info or not info.get("synth_dir"):
            continue
        name = info_path.parent.name
        synth_dir = Path(info["synth_dir"])
        tm = load_json(synth_dir / "target_measure.json")
        if tm is None:
            missing += 1
            continue
        decomp = Path(info["decomposition_folder"])
        recon = decomp / "recon.jpeg"
        for mk, pick in (info.get("picks") or {}).items():
            if not pick:
                continue
            k = int(mk[4:])
            path = info["cells"][mk][pick]
            cell = tm["cells"].get(os.path.relpath(path, synth_dir))
            if cell is None:
                missing += 1
                continue
            sid = f"{name}__main{k}"
            rows.append({
                "id": sid, "review": name, "decomp": decomp.name, "main": k, "n_inputs": len(info["inputs"]),
                "split": splits.get(sid, "not_in_dataset" if splits else ""),
                "kind": (info.get("kinds") or {}).get(mk), "own_type": own_types.get((name, k), ""),
                "clip_main": cell["clip"][k], "clip_margin": margin(cell["clip"], k),
                "dino_main": cell["dino"][k], "dino_margin": margin(cell["dino"], k),
                "closeness": tm["ref"]["clip_recon"][k] if tm["ref"].get("clip_recon") else None,
                "target": path, "inputs": info["inputs"], "recon": str(recon) if recon.exists() else None})
    if missing:
        print(f"[note] {missing} pick(s) / folder(s) without cached measurements were skipped")
    return rows


def frac(v, cond):
    v = [x for x in v if x is not None]
    return sum(cond(x) for x in v) / len(v) if v else float("nan")


def q(v, p):
    v = [x for x in v if x is not None]
    return float(np.percentile(v, p)) if v else float("nan")


def summarize(rows):
    print(f"\n{len(rows)} designated samples with a pick "
          f"({sum(r['split'] == 'train' for r in rows)} train, {sum(r['split'] == 'val' for r in rows)} val)")
    head = f"{'group':>16} {'n':>5} {'clip_m<0':>9} {'dino_m<0':>9} {'both<0':>7} {'clip_m p10/p50':>15} " \
           f"{'dino_m p10/p50':>15} {'close p10/p50':>14}"
    print(head)
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"type:{r['own_type'] or r['kind'] or '?'}"].append(r)
    for g, rs in sorted(groups.items(), key=lambda x: (x[0] != "all", -len(x[1]))):
        cm, dm, cl = [r["clip_margin"] for r in rs], [r["dino_margin"] for r in rs], [r["closeness"] for r in rs]
        both = sum(1 for r in rs if (r["clip_margin"] or 0) < 0 and (r["dino_margin"] or 0) < 0) / len(rs)
        print(f"{g:>16} {len(rs):>5} {frac(cm, lambda x: x < 0):>9.0%} {frac(dm, lambda x: x < 0):>9.0%} "
              f"{both:>7.0%} {q(cm, 10):>7.3f}/{q(cm, 50):<7.3f} {q(dm, 10):>7.3f}/{q(dm, 50):<7.3f} "
              f"{q(cl, 10):>6.2f}/{q(cl, 50):<6.2f}")
    print("clip_m / dino_m < 0: the target is closer to ANOTHER input than to its main (CLIP / DINOv2);"
          " both<0: by both measures")


def join_eval(rows, pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"\n[eval] no copy.csv matches {pattern}")
        return
    by_key = {(r["decomp"], r["main"]): r for r in rows}
    hits = []
    for f in files:
        for e in csv.DictReader(open(f)):
            if e.get("kind") != "main":
                continue
            r = by_key.get((e["folder"], int(e["main"])))
            if r is not None:
                hits.append((r, e))
    print(f"\neval: {len(hits)} generated designated images from {len(files)} copy.csv file(s), by clip_margin "
          f"of their training target (the same val samples repeat over checkpoints)")
    bins = [(-1, 0, "< 0"), (0, 0.03, "0 - 0.03"), (0.03, 0.08, "0.03 - 0.08"), (0.08, 2, ">= 0.08")]
    print(f"{'clip_margin':>12} {'n':>5} {'in_acc':>7} {'tgt_acc':>8} {'cos_main':>9} {'cos_tgt':>8} {'cos_t_in':>9}")
    for lo, hi, label in bins:
        es = [e for r, e in hits if r["clip_margin"] is not None and lo <= r["clip_margin"] < hi]

        def m(key):
            v = [float(e[key]) for e in es if e.get(key) not in ("", "None", None)]
            return sum(v) / len(v) if v else float("nan")
        print(f"{label:>12} {len(es):>5} {m('input_hit'):>7.2f} {m('target_hit'):>8.2f} {m('cos_main'):>9.2f} "
              f"{m('cos_target'):>8.2f} {m('cos_target_input'):>9.2f}")


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile_of(path, size, frame=None):
    img = Image.new("RGB", (size, size), (225, 225, 225))
    if path and Path(path).exists():
        img = Image.open(path).convert("RGB").resize((size, size))
    if frame:
        ImageDraw.Draw(img).rectangle([0, 0, size - 1, size - 1], outline=frame, width=5)
    return img


def draw_sheets(rows, key, args):
    rs = sorted((r for r in rows if r[key] is not None), key=lambda r: r[key])
    T, cap, gap = args.tile, 46, 6
    cols = 2 + 1 + max(r["n_inputs"] for r in rs) - 1
    f = font(12)
    for s in range(args.sheets):
        chunk = rs[s * args.sheet_rows:(s + 1) * args.sheet_rows]
        if not chunk:
            break
        W, H = gap + cols * (T + gap), gap + len(chunk) * (T + cap + gap)
        canvas = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(canvas)
        for i, r in enumerate(chunk):
            y = gap + i * (T + cap + gap)
            others = [p for j, p in enumerate(r["inputs"]) if j != r["main"]]
            tiles = [(r["inputs"][r["main"]], RED, f"main input_{r['main']} ({r['own_type'] or r['kind']})"),
                     (r["target"], GREEN, f"target  [{r['split']}]"), (r["recon"], None, "recon")] + \
                    [(p, None, Path(p).stem) for p in others]
            for j, (p, frame, label) in enumerate(tiles):
                x = gap + j * (T + gap)
                canvas.paste(tile_of(p, T, frame), (x, y))
                draw.text((x + 2, y + T + 2), label[:26], fill=BLACK, font=f)
            text = (f"{r['review'][:60]}\nclip_m {r['clip_margin']:+.3f}  dino_m {r['dino_margin']:+.3f}  "
                    f"close {r['closeness'] if r['closeness'] is None else round(r['closeness'], 2)}")
            draw.multiline_text((gap + 2, y + T + 16), text, fill=GRAY, font=f)
        out = args.out / f"sheet_{key}_{s:02d}.jpeg"
        canvas.save(out, quality=85)
        print(f"  {out}")


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = collect(args)
    if not rows:
        raise SystemExit("no picks with cached measurements found (check --review-dir and the synth folders)")
    with open(args.out / "main_target.csv", "w", newline="") as fh:
        keys = [k for k in rows[0] if k not in ("inputs",)]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    if args.eval:
        join_eval(rows, args.eval)
    print(f"\nsheets (worst first) and {args.out / 'main_target.csv'}:")
    for key in args.sort:
        draw_sheets(rows, key, args)


if __name__ == "__main__":
    main()

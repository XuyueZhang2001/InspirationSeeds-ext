# Frequently used commands (InspirationSeeds-ext, shared environment)

Collected from the work of late November to 2026-12-05, in pipeline order. See the README for what the options mean and why.

Conventions:
- Every command runs in the shared space; scripts are called as `python $SH/<script>.py`.
- Data commands run from `$FULL`: the manifests store relative paths and the cache keys are the resolved absolute paths, so from another folder the latents are not found.
- Give `--data-dir` / `--cache-dir` of training and evaluation as absolute paths: `args.json` then records absolute paths, and later evaluations need no overrides.
- Before a GPU job, check the free GPUs with `nvidia-smi`; never run an evaluation on a GPU that is training.

---

## 0. Environment

```bash
SH=/shared/sc331/genai/InspirationSeeds-ext
FULL=$SH/data/full_v2
RUNS=$SH/runs
source $SH/seeds-env/bin/activate
cd $FULL

nvidia-smi                                   # free GPUs
```

**Sync from /home to shared** (chgrp is not permitted on shared, hence `--no-g --no-o`; dry-run first to see what would change):

```bash
SRC=/home/xz127/InspirationSeeds/InspirationSeeds          # adjust to the source copy
rsync -a --no-g --no-o --dry-run --itemize-changes $SRC/runs/<run>/ $RUNS/<run>/ | head
rsync -a --no-g --no-o --info=progress2 $SRC/runs/<run>/ $RUNS/<run>/
rsync -a --no-g --no-o --info=progress2 $SRC/data/<folder>/ $FULL/data/<folder>/
```

**Fix the `drop/` symlinks** (the score_synth export writes absolute symlinks; after copying they still point to /home):

```bash
find $FULL/data/<selection>/review -type l | while read -r l; do
    t=$(readlink "$l")
    case "$t" in $SRC/*) ln -sfn "$FULL/${t#$SRC/}" "$l";; esac
done
```

Selections exported directly in shared do not need this.

---

## 1. Source images

```bash
# 20 random sources of the paper's training set -> samples/sources, samples/paper_inputs
python $SH/fetch_samples.py
```

`samples/source_v2` is the union of two folders of generated sources:

| Folder | Content |
|---|---|
| `$SH/generate_imgs/output/abstract/v1/sources` | abstract sources |
| `$SH/generate_imgs/curated_ideas/output/concepts/targets_a5_updated_vocab_camera_angle_change/sources` | concept sources |

Merge with `cp`, never `mv`. The existing file names carry a prefix (e.g. `a_0056_3`, `r_0405_a5`), apparently added at the merge to tell the two sources apart. The commands below rebuild it with `a_` for abstract and `r_` for concept sources; this rule is inferred from the file names, so compare names and counts with the existing `samples/source_v2` before merging again:

```bash
ABS=$SH/generate_imgs/output/abstract/v1/sources
CON=$SH/generate_imgs/curated_ideas/output/concepts/targets_a5_updated_vocab_camera_angle_change/sources
ls $ABS | wc -l; ls $CON | wc -l; ls samples/source_v2 | wc -l      # counts should add up
ls samples/source_v2 | head                                          # check the prefixes

# rebuild (only if needed): prefix a_ for abstract, r_ for concept sources (inferred)
mkdir -p samples/source_v2
for f in $ABS/*; do cp -n "$f" "samples/source_v2/a_$(basename "$f")"; done
for f in $CON/*; do cp -n "$f" "samples/source_v2/r_$(basename "$f")"; done
```

---

## 2. Decomposition (sweep + scoring)

```bash
SRC_DIR=samples/source_v2
SWEEP=output/decompose/sweep_source_v2
GEN=generate_source/v2          # synthesis sources (main picks of score_sweep.py)

# 1. sweep: decompose.py over top-k x clean-frac x seed (default 32 64 x 0.3 0.5 0.7 x 0 1), 768 px
python $SH/decompose_sweep.py --image-dir $SRC_DIR --output-dir $SWEEP --gpus 0-7

# 2. scoring: CLIP / DINOv2 + Qwen3-VL (first run slow, later runs read the caches)
python $SH/score_sweep.py --sweep-root $SWEEP --image-dir $SRC_DIR --gpus 0-7

# 3. check $SWEEP/_review/overview_*.jpeg, fix single images in $SWEEP/overrides.csv
#    (stem,no_main,main), rescore and export
python $SH/score_sweep.py --sweep-root $SWEEP --export-no-main data/no_main_v2 --export-main $GEN
```

- One image, with diagnostic images: `python $SH/decompose.py --image <img> --output-dir output/decompose/test --debug-images`
- Once synthesis has started, do not change the main picks and export again: the export deletes folders that are no longer picks, and the synthesized targets lose their inputs.

---

## 3. Designated-subject target synthesis

```bash
SYNTH=data/synth_v2

# round 1: one seed for every main (3 t x 3 strength per main, 1024 px)
python $SH/synthesize_sweep.py --root $GEN --output-dir $SYNTH --seeds 0 --gpus 0-7

# first scoring (fills the caches), see section 4 for the options
python $SH/score_synth.py --synth-root $SYNTH --decomp-root data/no_main_v2 \
    --source-dir samples/source_v2 --inventory-dir $SWEEP/_sources \
    --copy-max 0.82 --dino-copy-max 0.9 --gpus 0-7

# round 2: second seed only for mains without a pick, then score again
python $SH/synthesize_sweep.py --root $GEN --output-dir $SYNTH --seeds 0,1 --retry-unpicked --gpus 0-7
```

Add `--limit 3` for a quick test, `--no-attr-mains` for object mains only.

---

## 4. Target selection (`score_synth.py`)

Common options. Always use **the same relative paths, from `$FULL`**; otherwise the caches do not match and CLIP / DINO are recomputed:

```bash
COMMON="--decomp-root data/no_main_v2 --source-dir samples/source_v2 \
    --inventory-dir output/decompose/sweep_source_v2/_sources --copy-max 0.82 --dino-copy-max 0.9"
```

**Export a selection** (v5 setting: lift ≥ 0, CLIP margin ≥ 0):

```bash
python $SH/score_synth.py --synth-root data/synth_v2_clean $COMMON \
    --lift-min 0 --margin-min 0 \
    --export-review data/selection_v5_clean_lift000_clip0/review
# every run rewrites _review/: keep a copy to compare settings later
mkdir -p data/synth_v2_clean/_review_v5_lift000_clip0
cp data/synth_v2_clean/_review/{cells.csv,picks.csv,summary.json} data/synth_v2_clean/_review_v5_lift000_clip0/
```

Check:
- the last line should be `new work: none (all cached)`;
- the number of `mains with a pick`;
- the fail reasons in `summary.json` (`no_effect` / `not_dominant`).

**Consistency check** (is each target closer to its own main than to the other inputs; grouped by `clip_margin`, optionally joined with evaluation results):

```bash
python $SH/check_main_target.py --review-dir data/selection_v2/review --data-dir data/multiref_v2 \
    --synth-root data/synth_v2 --eval "$RUNS/v4_full*/checkpoint-*/eval*/copy.csv" \
    --out $SH/outputs/main_target_check
```

**Exclude mains permanently at the synth level** (copy the synth root, set them to `none` in `overrides.csv`, export again):

```bash
rsync -a --exclude '_review' --exclude '_logs' data/synth_v2/ data/synth_v2_clean/
# data/synth_v2_clean/overrides.csv: one line "folder,main,none" per excluded main
python $SH/score_synth.py --synth-root data/synth_v2_clean $COMMON --lift-min 0 \
    --export-review data/selection_v2_clean_lift000/review
```

**Count the folders with ≥ 2 picked mains per selection** (train / val split of `multiref_v2`):

```bash
python - <<'EOF'
import json
from collections import Counter
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".webp"}
SELECTIONS = [
    "data/selection_v2_clean_lift000/review",
    "data/selection_v5_clean_lift000_clip0/review",
]
val_stems = {json.loads(l)["stem"] for l in open("data/multiref_v2/val.jsonl")}

def picked_mains(folder):
    """Number of main<k>/ subfolders whose keep/ holds an image."""
    return sum(1 for m in folder.glob("main*")
               if (m / "keep").is_dir() and any(f.suffix.lower() in IMG for f in (m / "keep").iterdir()))

for sel in SELECTIONS:
    root = Path(sel)
    if not root.is_dir():
        print(sel, "(missing)"); continue
    counts, n2_train, n2_val = Counter(), 0, 0
    for f in (p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        k = picked_mains(f)
        counts[k] += 1
        if k >= 2:
            if f.name.split("_topk")[0] in val_stems:
                n2_val += 1
            else:
                n2_train += 1
    mains = sum(k * c for k, c in counts.items())
    print(f"{sel}: mains {mains}, >=2 mains: train {n2_train} / val {n2_val}, per folder {dict(sorted(counts.items()))}")
EOF
```

---

## 5. Building the dataset

**Keep the old validation split**: build into a temporary folder; train = every sample whose stem is not in the old validation set, val = copy of `multiref_v2/val.jsonl`. The cache `multiref_v2/cache` is shared.

```bash
python $SH/build_dataset.py --decomp-root data/no_main_v2 \
    --review-dir data/selection_v5_clean_lift000_clip0/review \
    --source-dir samples/source_v2 --output-dir data/_tmp_multiref_v5
mkdir -p data/multiref_v5
python - <<'EOF'
import json
val = [json.loads(l) for l in open("data/multiref_v2/val.jsonl")]
val_stems = {r["stem"] for r in val}
rows = [json.loads(l) for f in ("train", "val") for l in open(f"data/_tmp_multiref_v5/{f}.jsonl")]
train = [r for r in rows if r["stem"] not in val_stems]
with open("data/multiref_v5/train.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in train)
with open("data/multiref_v5/val.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in val)
n = lambda rs, p: sum(r["pool"] == p for r in rs)
print("train unspecified / designated:", n(train, "unspecified"), n(train, "designated"))
print("val   unspecified / designated:", n(val, "unspecified"), n(val, "designated"))
EOF
python $SH/cache_features.py --manifest-dir $FULL/data/multiref_v5 --cache-dir $FULL/data/multiref_v2/cache \
    --target-size 1024 --ref-augs 4
```

**Clean validation set**: keep the designated samples whose target is the v5 pick, and every unspecified sample. For evaluation only; `multiref_v5` is not changed.

```bash
python - <<'EOF'
import json, shutil
from collections import Counter
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".webp"}
SEL = Path("data/selection_v5_clean_lift000_clip0/review")
SRC, OUT = Path("data/multiref_v5"), Path("data/multiref_v5_valclean")

val = [json.loads(l) for l in open(SRC / "val.jsonl")]
stats, kept = Counter(), []
for r in val:
    if r["pool"] != "designated":
        kept.append(r); continue
    keep = SEL / Path(r["folder"]).name / f"main{r['main']}" / "keep"
    v5 = {f.name for f in keep.iterdir() if f.suffix.lower() in IMG} if keep.is_dir() else set()
    old = {Path(t).name for t in r["targets"]}
    key = "no pick in v5" if not v5 else ("same target" if old & v5 else "different target")
    stats[key] += 1
    if key == "same target":
        kept.append(r)
print(dict(stats))
OUT.mkdir(exist_ok=True)
shutil.copy(SRC / "train.jsonl", OUT / "train.jsonl")
with open(OUT / "val.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in kept)
EOF
```

**Check that the cache is complete** (training loads a latent only when it is drawn, so a missing one fails mid-run):

```bash
PYTHONPATH=$SH python - <<'EOF'
import json
from pathlib import Path
from multiref.data import cache_file

CACHE = Path("data/multiref_v2/cache")
cfg = json.load(open(CACHE / "config.json"))
rows = [json.loads(l) for s in ("train", "val") for l in open(f"data/multiref_v5/{s}.jsonl")]
refs = {x for r in rows for x in r["inputs"]}
tgts = {x for r in rows for x in r["targets"]}
print("missing refs:", sum(not cache_file(CACHE, p, cfg["ref_size"]).exists() for p in refs), "/", len(refs))
print("missing targets:", sum(not cache_file(CACHE, p, cfg["target_size"]).exists() for p in tgts), "/", len(tgts))
EOF
```

---

## 6. Training (two stages + weight averaging)

```bash
DATA="--data-dir $FULL/data/multiref_v5 --cache-dir $FULL/data/multiref_v2/cache"

# stage 1: from the base model, constant lr 3e-4, 30000 steps
python $SH/train_multiref.py --gpus 0,1,2,3 $DATA --output-dir $RUNS/v5_full \
    --ref-aug-prob 0.5 --max-steps 30000 --grad-accum 1 --lr 3e-4 --warmup-steps 200 \
    --unspec-schedule 0.5 --designated-sigma logit_normal --designated-sigma-mean 1.0 \
    --val-every 500 --save-every 2000

# average the plateau (window chosen from the evaluation, section 7)
python $SH/average_lora.py --checkpoints $RUNS/v5_full/checkpoint-0{22,24,26,28,30}000 \
    --output $RUNS/v5_full_avg/checkpoint-avg_022000-030000

# stage 2: from the average, lr 1e-4, higher sigma for designated samples, 6000 steps
python $SH/train_multiref.py --gpus 0,1,2,3 $DATA --output-dir $RUNS/v5_lowlr_hs \
    --init-lora $RUNS/v5_full_avg/checkpoint-avg_022000-030000/lora \
    --ref-aug-prob 0.5 --max-steps 6000 --grad-accum 1 --lr 1e-4 --warmup-steps 100 \
    --unspec-schedule 0.4 --designated-sigma logit_normal --designated-sigma-mean 1.5 \
    --val-every 500 --image-every 1000 --save-every 1000

# average again = the model to use
python $SH/average_lora.py --checkpoints $RUNS/v5_lowlr_hs/checkpoint-00{3,4,5,6}000 \
    --output $RUNS/v5_lowlr_hs_avg/checkpoint-avg_003000-006000
```

- After the start, `grep -E '"data_dir"|"cache_dir"' $RUNS/v5_full/args.json` should show absolute paths.
- After averaging, `shrink` in the output of `average_lora.py` should not be much below 1.
- During training, look at `$RUNS/<run>/samples/step_XXXXXX.jpeg` and the log summary below.

**Log summary** (validation loss and designation gap, one line per 2000 steps):

```bash
python - <<'EOF'
import json
rows = [json.loads(l) for l in open("/shared/sc331/genai/InspirationSeeds-ext/runs/v5_full/log.jsonl")]
v = {r["step"]: r for r in rows if "val_loss_designated" in r}
g = {r["step"]: r for r in rows if "gap" in r}
print(" step   v_des   v_uns    gap_s0.9  gap_acc  gap_none")
for s in sorted(v):
    if s % 2000 == 0 and s in g:
        print(f"{s:6d} {v[s]['val_loss_designated']:.4f} {v[s]['val_loss_unspecified']:.4f} "
              f"{g[s]['gap_s0.9']:+.4f}  {g[s]['gap_acc']:.2f}    {g[s]['gap_none']:+.4f}")
EOF
```

---

## 7. Evaluation

**Evaluate on the clean validation set**, one GPU per checkpoint, results in `<ckpt>/eval_valclean/`:

```bash
cd $FULL
EVAL="--split val --max-samples 32 --data-dir $FULL/data/multiref_v5_valclean --cache-dir $FULL/data/multiref_v2/cache"
mkdir -p $SH/outputs/eval_logs
run() {   # run <gpu> <checkpoint> <log name>
    CUDA_VISIBLE_DEVICES=$1 nohup python $SH/eval_multiref.py --checkpoint $2 $EVAL \
        --output-dir $2/eval_valclean > $SH/outputs/eval_logs/valclean_$3.log 2>&1 &
}
run 0 $RUNS/v5_full/checkpoint-022000                  v5_full_022000
run 1 $RUNS/v5_full_avg/checkpoint-avg_022000-030000   v5_full_avg
tail -n 2 $SH/outputs/eval_logs/valclean_*.log
```

- Full validation set (comparable with the earlier results): `--data-dir $FULL/data/multiref_v5` and `--output-dir $2/eval`.
- Main guidance: add `--main-guidance 1.25 --main-guidance-min-sigma 0.5` and use another `--output-dir` (e.g. `$2/eval_valclean_mg1.25`).
- One evaluation takes about 1.5–2 h; with 32 samples the accuracies have a noise of about ±0.08.

**Summary table**:

```bash
cd $SH
python - <<'EOF'
import json
from pathlib import Path

R = Path("runs")
EVAL_DIR = "eval_valclean"           # or "eval" for the full validation split
CKPTS = [f"v5_full/checkpoint-0{s}000" for s in (22, 24, 26, 28, 30)] + [
    "v5_full_avg/checkpoint-avg_022000-030000",
    "v4_full_avg/checkpoint-avg_022000-030000",
    "v4_lowlr_hs_avg/checkpoint-avg_003000-006000",
]
KEYS = ["copy_rate", "near_copy_rate", "input_acc", "target_acc", "cos_main", "cos_target_input", "cos_target"]
print(f"{'checkpoint':<46}" + "".join(f"{k[:12]:>13}" for k in KEYS))
for c in CKPTS:
    f = R / c / EVAL_DIR / "summary.json"
    if not f.exists():
        print(f"{c:<46} (missing)"); continue
    cp = json.load(open(f)).get("copy", {})
    print(f"{c:<46}" + "".join(f"{cp[k]:>13.3f}" if isinstance(cp.get(k), (int, float)) else f"{'-':>13}" for k in KEYS))
EOF
```

Reading it: higher `target_acc` and `input_acc` are better; `cos_main` should approach `cos_target_input` (clearly below = the main is followed too weakly, clearly above = the main is copied); `near_copy_rate` should be low; `cos_target` is how close the outputs get to their targets in absolute terms.

**Inference**:

```bash
python $SH/generate_multi.py --folder data/no_main_v2/<folder> --main 2 \
    --lora $RUNS/v4_lowlr_hs_avg/checkpoint-avg_003000-006000/lora \
    --main-guidance 1 1.25 --main-guidance-min-sigma 0.5 --num-seeds 2 --output-dir $SH/outputs/multi
```

**Unseen inputs** (generated simple objects, 2 / 3 / 4 inputs, with and without a main; `--original` tests the released Inspiration Seeds LoRA): see `python $SH/test_unseen.py --help`. Earlier results are in `$SH/outputs/unseen/`; `--sets-from $SH/outputs/unseen/lowlr_avg/sets.json` reuses the same input sets.

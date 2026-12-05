# 常用指令（InspirationSeeds-ext，shared 环境）

整理自 2026-11 底到 12-05 的对话，按流程顺序排列。参数含义和原理见 README。

约定：
- 所有命令都在 shared 里运行。脚本用 `python $SH/<script>.py` 调用。
- 数据相关的命令在 `$FULL` 目录下运行：manifest 里存的是相对路径，cache 的 key 是解析后的绝对路径，换目录运行会找不到 latent。
- 训练和评估的 `--data-dir`、`--cache-dir` 写绝对路径，这样 `args.json` 里记的就是绝对路径，之后评估不用再覆盖。
- 占 GPU 的命令先用 `nvidia-smi` 看哪些卡空闲；评估不要和训练抢同一张卡。

---

## 0. 环境

```bash
SH=/shared/sc331/genai/InspirationSeeds-ext
FULL=$SH/data/full_v2
RUNS=$SH/runs
source $SH/seeds-env/bin/activate
cd $FULL

nvidia-smi                                   # free GPUs
```

**从 /home 同步到 shared**（shared 上不能 chgrp，所以要加 `--no-g --no-o`；先 dry-run 看会改哪些文件）：

```bash
SRC=/home/xz127/InspirationSeeds/InspirationSeeds          # adjust to the source copy
rsync -a --no-g --no-o --dry-run --itemize-changes $SRC/runs/<run>/ $RUNS/<run>/ | head
rsync -a --no-g --no-o --info=progress2 $SRC/runs/<run>/ $RUNS/<run>/
rsync -a --no-g --no-o --info=progress2 $SRC/data/<folder>/ $FULL/data/<folder>/
```

**修复 `drop/` 软链接**（score_synth 导出时生成的是绝对路径的软链接，复制后仍指向 /home）：

```bash
find $FULL/data/<selection>/review -type l | while read -r l; do
    t=$(readlink "$l")
    case "$t" in $SRC/*) ln -sfn "$FULL/${t#$SRC/}" "$l";; esac
done
```

在 shared 里直接生成的 selection 不需要做这一步。

---

## 1. Source images

```bash
# 20 random sources of the paper's training set -> samples/sources, samples/paper_inputs
python $SH/fetch_samples.py
```

`samples/source_v2` 由两个生成结果的文件夹合并而成：

| 来源 | 内容 |
|---|---|
| `$SH/generate_imgs/output/abstract/v1/sources` | 抽象类 source |
| `$SH/generate_imgs/curated_ideas/output/concepts/targets_a5_updated_vocab_camera_angle_change/sources` | concept 类 source |

合并时用 `cp`，不要用 `mv`。现有文件名带前缀（例如 `a_0056_3`、`r_0405_a5`），看起来是在合并时加上去、用来区分两个来源的。下面的命令按"抽象类加 `a_`、concept 类加 `r_`"重建，是根据文件名推断的；重新合并前，先和现有的 `samples/source_v2` 对一下文件名和数量：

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

## 2. 图像分解（decompose sweep + 打分）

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

- 单张图测试：`python $SH/decompose.py --image <img> --output-dir output/decompose/test --debug-images`
- 一旦开始合成，就不要再改 main pick 并重新导出：导出会删除不再被选中的文件夹，已经合成的 target 就找不到对应的 input 了。

---

## 3. 指定主体的 target 合成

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

测试少量文件夹时加 `--limit 3`；只要物体类 main 时加 `--no-attr-mains`。

---

## 4. 数据筛选（score_synth 选 target）

公共参数。每次都要用**相同的相对路径、在 `$FULL` 下运行**，否则缓存对不上，会重新计算 CLIP / DINO：

```bash
COMMON="--decomp-root data/no_main_v2 --source-dir samples/source_v2 \
    --inventory-dir output/decompose/sweep_source_v2/_sources --copy-max 0.82 --dino-copy-max 0.9"
```

**导出一个 selection**（v5 用的设置：lift ≥ 0，CLIP margin ≥ 0）：

```bash
python $SH/score_synth.py --synth-root data/synth_v2_clean $COMMON \
    --lift-min 0 --margin-min 0 \
    --export-review data/selection_v5_clean_lift000_clip0/review
# every run rewrites _review/: keep a copy to compare settings later
mkdir -p data/synth_v2_clean/_review_v5_lift000_clip0
cp data/synth_v2_clean/_review/{cells.csv,picks.csv,summary.json} data/synth_v2_clean/_review_v5_lift000_clip0/
```

检查：
- 最后一行应该是 `new work: none (all cached)`；
- `mains with a pick` 的数量；
- `summary.json` 里 fail reasons 的分布（`no_effect` / `not_dominant`）。

**一致性检查**（target 是否更像它自己的 main；结果按 clip_margin 分组，可以和评估结果对照）：

```bash
python $SH/check_main_target.py --review-dir data/selection_v2/review --data-dir data/multiref_v2 \
    --synth-root data/synth_v2 --eval "$RUNS/v4_full*/checkpoint-*/eval*/copy.csv" \
    --out $SH/outputs/main_target_check
```

**在 synth 层永久排除一部分 main**（复制 synth root，在 `overrides.csv` 里写 `none`，再重新导出）：

```bash
rsync -a --exclude '_review' --exclude '_logs' data/synth_v2/ data/synth_v2_clean/
# data/synth_v2_clean/overrides.csv: one line "folder,main,none" per excluded main
python $SH/score_synth.py --synth-root data/synth_v2_clean $COMMON --lift-min 0 \
    --export-review data/selection_v2_clean_lift000/review
```

**统计每个 selection 里有 ≥ 2 个 main 被选中的文件夹数**（按 `multiref_v2` 的 val 划分 train / val）：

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

## 5. 构建数据集

**保留旧的 val 划分**：先 build 到临时目录，train 取所有 stem 不在旧 val 里的样本，val 直接复制 `multiref_v2` 的。cache 共用 `multiref_v2/cache`。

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

**clean val**：只保留 target 和 v5 选择一致的 designated 样本，unspecified 全部保留。只用于评估，不改动 `multiref_v5`。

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

**检查 cache 是否完整**（训练是用到时才读 latent，缺了会在中途报错）：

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

## 6. 训练（两阶段 + 权重平均）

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

- 刚开始训练时检查 `grep -E '"data_dir"|"cache_dir"' $RUNS/v5_full/args.json`，应该是绝对路径。
- 平均之后看 `average_lora.py` 输出的 `shrink`，不应该远小于 1。
- 训练过程看 `$RUNS/<run>/samples/step_XXXXXX.jpeg` 和下面的 log 汇总。

**log 汇总**（val loss 和 designation gap，每 2000 步一行）：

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

## 7. 评估

**在 clean val 上评估**，一个 checkpoint 占一张卡，结果写到 `<ckpt>/eval_valclean/`：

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

- 评估完整 val（和以前的结果可比）：把 `--data-dir` 换成 `$FULL/data/multiref_v5`，`--output-dir` 换成 `$2/eval`。
- main guidance：加 `--main-guidance 1.25 --main-guidance-min-sigma 0.5`，并改用另一个 `--output-dir`（比如 `$2/eval_valclean_mg1.25`）。
- 每个评估大约 1.5–2 小时；32 个样本时各项准确率的误差约 ±0.08。

**汇总表**：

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

怎么看：`target_acc`、`input_acc` 越高越好；`cos_main` 要接近 `cos_target_input`，明显低于它说明跟 main 跟得不够，明显高于它说明在复制 main；`near_copy_rate` 要低；`cos_target` 是生成图和 target 的绝对接近程度。

**推理**：

```bash
python $SH/generate_multi.py --folder data/no_main_v2/<folder> --main 2 \
    --lora $RUNS/v4_lowlr_hs_avg/checkpoint-avg_003000-006000/lora \
    --main-guidance 1 1.25 --main-guidance-min-sigma 0.5 --num-seeds 2 --output-dir $SH/outputs/multi
```

**陌生输入测试**（生成简单物体图，测 2/3/4 张输入、有无 main 的情况；原 Inspiration Seeds 的 LoRA 用 `--original`）：`python $SH/test_unseen.py --help` 查看参数。之前的结果在 `$SH/outputs/unseen/`，用 `--sets-from $SH/outputs/unseen/lowlr_avg/sets.json` 可以复用同一批输入组。

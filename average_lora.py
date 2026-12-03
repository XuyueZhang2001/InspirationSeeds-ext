"""average_lora.py -- average the LoRA weights of several checkpoints of one train_multiref.py run.

With a constant learning rate the LoRA keeps wandering around a flat minimum: the validation loss
barely changes between checkpoints, but generation (does the output follow the designated main?)
switches between "follows the main" and "every main gives the same image". Averaging the weights of
checkpoints along the same trajectory (stochastic weight averaging) lands closer to the center of
that region and is usually more stable than any single checkpoint.

What is averaged
    lora/<*.safetensors>          every LoRA tensor (lora_A and lora_B separately), in float32,
                                  saved in the dtype of the first checkpoint; the safetensors
                                  metadata (adapter config: rank, alpha, target modules) is kept
    role_embedding.safetensors    averaged too if every checkpoint has one (role "embed" runs)

    lora_A and lora_B are averaged separately, so the averaged update avg(B) @ avg(A) is not exactly
    avg(B @ A). For checkpoints of one run (same initialization, small steps) the difference is small;
    the script reports it on a few modules (--check-modules) so it can be verified. Do NOT average
    checkpoints of different runs: their factors are not aligned.

Output (--output, a checkpoint-like folder that eval_multiref.py and --init-lora accept)
    <output>/lora/<same file name>      averaged LoRA
    <output>/role_embedding.safetensors  (only if present in every checkpoint)
    <output>/average_info.json           checkpoints, weights, update-spread diagnostics
    <output>/../args.json                copied from the run (eval_multiref.py reads the run settings
                                         from <checkpoint>/../args.json)

The output is meant for a separate run folder (e.g. runs/v4_full_avg/), not inside the original run,
so scripts that list checkpoint-XXXXXX folders of the run are not confused.

Usage
    python average_lora.py \\
        --checkpoints runs/v4_full/checkpoint-0{22,24,26,28,30}000 \\
        --output runs/v4_full_avg/checkpoint-avg_022000-030000

    # evaluate like any checkpoint
    CUDA_VISIBLE_DEVICES=1 python eval_multiref.py \\
        --checkpoint runs/v4_full_avg/checkpoint-avg_022000-030000 --split val --max-samples 32

    # warm start of a low-lr run from the average
    python train_multiref.py ... --init-lora runs/v4_full_avg/checkpoint-avg_022000-030000/lora
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def parse_args():
    p = argparse.ArgumentParser(description="Average the LoRA weights of several checkpoints of one run")
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True,
                   help="checkpoint-XXXXXX folders of ONE train_multiref.py run (at least 2)")
    p.add_argument("--output", type=Path, required=True,
                   help="Output checkpoint folder, e.g. runs/v4_full_avg/checkpoint-avg_022000-030000")
    p.add_argument("--weights", type=float, nargs="+", default=None,
                   help="Weight per checkpoint (normalized to sum 1); default: uniform")
    p.add_argument("--run-args", type=Path, default=None,
                   help="args.json of the run (default: <first checkpoint>/../args.json)")
    p.add_argument("--check-modules", type=int, default=16,
                   help="Number of random LoRA modules on which the factor-averaging error is reported (0 = off)")
    p.add_argument("--device", default="cpu", help="Device for the diagnostic matrix products (cpu or cuda)")
    p.add_argument("--seed", type=int, default=0, help="Seed of the module choice for the diagnostics")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output folder")
    return p.parse_args()


def lora_file(ckpt: Path) -> Path:
    """The single .safetensors file in <ckpt>/lora."""
    files = sorted((ckpt / "lora").glob("*.safetensors"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one .safetensors file in {ckpt / 'lora'}, found {len(files)}")
    return files[0]


def read_safetensors(path: Path):
    """(tensors, metadata) of a safetensors file."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return tensors, meta


def weighted_mean(states, weights):
    """Weighted mean of a list of state dicts with identical keys and shapes, in float32."""
    keys = list(states[0])
    for i, s in enumerate(states[1:], 1):
        if set(s) != set(keys):
            missing, extra = set(keys) - set(s), set(s) - set(keys)
            raise ValueError(f"checkpoint {i}: different tensor names ({len(missing)} missing, {len(extra)} extra)")
    out = {}
    for k in keys:
        shapes = {tuple(s[k].shape) for s in states}
        if len(shapes) != 1:
            raise ValueError(f"tensor {k}: different shapes {shapes} (different LoRA rank?)")
        acc = torch.zeros(states[0][k].shape, dtype=torch.float32)
        for s, w in zip(states, weights):
            acc += w * s[k].float()
        out[k] = acc
    return out


def lora_pairs(keys):
    """(prefix, A key, B key) of every LoRA module (diffusers names ...lora_A.weight / ...lora_B.weight)."""
    pairs = []
    for k in keys:
        if ".lora_A." in k:
            b = k.replace(".lora_A.", ".lora_B.")
            if b in keys:
                pairs.append((k.split(".lora_A.")[0], k, b))
    return sorted(pairs)


def factor_diagnostics(states, avg, weights, n_modules, device, seed):
    """On random modules: error of avg(B) @ avg(A) w.r.t. avg(B @ A), and spread of the checkpoints.

    err     ||avgB avgA - avg(BA)|| / ||avg(BA)||   (cost of averaging the factors separately)
    spread  mean_i ||B_i A_i - avg(BA)|| / ||avg(BA)||  (how far the checkpoints are from each other)
    shrink  ||avgB avgA|| / mean_i ||B_i A_i||        (< 1: the average update is smaller than a single one)
    """
    pairs = lora_pairs(set(avg))
    if not pairs or n_modules <= 0:
        return None
    chosen = random.Random(seed).sample(pairs, min(n_modules, len(pairs)))
    rows = []
    for name, ka, kb in chosen:
        deltas = [s[kb].float().to(device) @ s[ka].float().to(device) for s in states]
        mean_delta = sum(w * d for w, d in zip(weights, deltas))
        avg_delta = avg[kb].to(device) @ avg[ka].to(device)
        ref = mean_delta.norm().item() + 1e-12
        rows.append({
            "module": name,
            "err": (avg_delta - mean_delta).norm().item() / ref,
            "spread": sum((d - mean_delta).norm().item() for d in deltas) / len(deltas) / ref,
            "shrink": avg_delta.norm().item() / (sum(d.norm().item() for d in deltas) / len(deltas) + 1e-12),
        })
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in ("err", "spread", "shrink")}
    return {"modules": len(rows), "mean": mean, "per_module": rows}


def main():
    args = parse_args()
    ckpts = [c.resolve() for c in args.checkpoints]
    if len(ckpts) < 2:
        raise ValueError("give at least 2 checkpoints")
    for c in ckpts:
        if not (c / "lora").is_dir():
            raise FileNotFoundError(f"{c / 'lora'} not found")
    if len({c.parent for c in ckpts}) > 1:
        print("[warn] the checkpoints come from different run folders; averaging only makes sense for ONE run")

    if args.weights is None:
        weights = [1.0 / len(ckpts)] * len(ckpts)
    else:
        if len(args.weights) != len(ckpts) or any(w < 0 for w in args.weights) or sum(args.weights) <= 0:
            raise ValueError("--weights needs one non-negative weight per checkpoint")
        weights = [w / sum(args.weights) for w in args.weights]

    out = args.output
    if out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)

    # ---------------- LoRA ----------------
    files = [lora_file(c) for c in ckpts]
    states, metas = zip(*(read_safetensors(f) for f in files))
    if any(m != metas[0] for m in metas[1:]):
        print("[warn] the LoRA metadata (adapter config) differs between checkpoints; the first one is kept")
    dtype = next(iter(states[0].values())).dtype
    avg = weighted_mean(list(states), weights)
    (out / "lora").mkdir(parents=True)
    save_file({k: v.to(dtype).contiguous() for k, v in avg.items()}, str(out / "lora" / files[0].name),
              metadata=metas[0])
    n_params = sum(v.numel() for v in avg.values())
    print(f"averaged {len(avg)} LoRA tensors ({n_params / 1e6:.1f} M parameters, saved as {dtype}) "
          f"from {len(ckpts)} checkpoints -> {out / 'lora' / files[0].name}")

    # ---------------- role embedding (role "embed" runs only) ----------------
    embs = [c / "role_embedding.safetensors" for c in ckpts]
    role_saved = False
    if all(e.exists() for e in embs):
        e_states, e_metas = zip(*(read_safetensors(e) for e in embs))
        e_dtype = next(iter(e_states[0].values())).dtype
        e_avg = weighted_mean(list(e_states), weights)
        save_file({k: v.to(e_dtype).contiguous() for k, v in e_avg.items()},
                  str(out / "role_embedding.safetensors"), metadata=e_metas[0])
        role_saved = True
        print("averaged role_embedding.safetensors")
    elif any(e.exists() for e in embs):
        print("[warn] only some checkpoints have role_embedding.safetensors; not averaged")

    # ---------------- run settings for eval_multiref.py ----------------
    run_args = args.run_args or ckpts[0].parent / "args.json"
    dst_args = out.parent / "args.json"
    if run_args.exists():
        if dst_args.exists() and dst_args.resolve() != run_args.resolve() \
                and dst_args.read_text() != run_args.read_text():
            print(f"[warn] {dst_args} exists and differs from {run_args}; left unchanged")
        elif not dst_args.exists():
            shutil.copy2(run_args, dst_args)
            print(f"copied {run_args} -> {dst_args}")
    else:
        print(f"[warn] {run_args} not found: pass --run-args to eval_multiref.py")

    # ---------------- diagnostics ----------------
    diag = factor_diagnostics(list(states), avg, weights, args.check_modules, args.device, args.seed)
    if diag is not None:
        m = diag["mean"]
        print(f"factor averaging on {diag['modules']} modules: err {m['err']:.3f}, "
              f"spread {m['spread']:.3f}, shrink {m['shrink']:.3f}")
        print("  err    relative error of avg(B)@avg(A) vs avg(B@A) (small, e.g. < 0.1, is fine)")
        print("  spread mean distance of a checkpoint's update from the average (how much the run wanders)")
        print("  shrink norm of the averaged update / mean norm of a single update (< 1: averaging shrinks it)")

    info = {"checkpoints": [str(c) for c in ckpts], "weights": weights, "lora_file": files[0].name,
            "dtype": str(dtype), "role_embedding": role_saved, "run_args": str(run_args),
            "factor_diagnostics": diag}
    with open(out / "average_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"wrote {out / 'average_info.json'}")


if __name__ == "__main__":
    main()

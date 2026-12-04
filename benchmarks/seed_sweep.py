#!/usr/bin/env python3
# Copyright (c) 2026 Joshua Almeida
"""Sweep codec base_seeds for the MNIST MLP at fixed bits-per-weight settings.

Companion to https://github.com/fitzyracing1/subbit (MIT). This repository
does not modify subbit; it depends on it and records a leaderboard of seeds.

How this repo picks seeds and scales
------------------------------------
A trained MLP is the target (initialization seed 0, 3,000 Adam steps, cached
under $SUBBIT_DATA).  ``subbit.nn.compress`` encodes every weight matrix with
``subbit.codec.encode``:

- The matrix is flattened and cut into blocks of ``block`` weights.
- For stage ``m``, a codebook of ``K = 2**seed_bits`` Gaussian vectors is drawn
  from ``numpy.random.PCG64([base_seed + layer_index, m, block])``.
- Each block keeps the candidate with the largest absolute cosine, and a
  least-squares scale that is then quantised to ``scale_bits``.
- ``finetune_scales`` freezes those seeds and tunes only the per-block scales
  and the fp16 biases.  Storage cost does not change.

This script leaves the trained weights, block size, seed bits, and scale bits
fixed, and varies ``base_seed``.  Each seed is scored on the MNIST test set
both right after encoding and after the same 600-step scale fine-tune used by
``mnist_sweep.py``.  Results go to ``results/seed_sweep.csv`` and
``LEADERBOARD.md``.

The 0.28 bits/weight setting (block 64, 12 seed bits) is the closest
*searched* setting in the published table to 0.25 bits/weight.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Limit BLAS threads in the parent before numpy is imported, so workers
# spawned later inherit a single-thread setting and can run in parallel.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS, cached_model, write_csv, write_json  # noqa: E402
from subbit.data import load_mnist  # noqa: E402
from subbit.nn import MLP, bit_report, compress, finetune_scales, train  # noqa: E402

# Closest published searched settings to the 0.09 / 0.25 / 0.53 targets.
SETTINGS = [
    {"name": "0.53", "block": 32, "seed_bits": 12, "scale_bits": 4, "stages": 1,
     "search": True},
    {"name": "0.28", "block": 64, "seed_bits": 12, "scale_bits": 4, "stages": 1,
     "search": True},
    {"name": "0.09", "block": 256, "seed_bits": 12, "scale_bits": 4, "stages": 1,
     "search": True},
]

# Published fine-tuned test accuracy at base_seed 0 (results/mnist_sweep.csv).
PUBLISHED = {
    "0.53": {"bits_per_weight": 0.52842, "acc_post": 0.5573, "acc_finetuned": 0.9603},
    "0.28": {"bits_per_weight": 0.27884, "acc_post": 0.1746, "acc_finetuned": 0.9097},
    "0.09": {"bits_per_weight": 0.09165, "acc_post": 0.0889, "acc_finetuned": 0.8481},
}

FT_LR = 3e-3
FT_SEED = 0
TRAIN_STEPS = 3000
TRAIN_BATCH = 128
TRAIN_LR = 1e-3
INIT_SEED = 0
ARCH = [784, 256, 128, 10]
TOP_K = 10


def summarize(accs):
    """Return best / median / worst for a list of accuracies."""
    if not accs:
        return {"best": None, "median": None, "worst": None}
    xs = sorted(float(a) for a in accs)
    return {"best": xs[-1], "median": statistics.median(xs), "worst": xs[0]}


def _job_args(setting, base_seed, ft_steps):
    return (setting["name"], setting["block"], setting["seed_bits"],
            setting["scale_bits"], setting["stages"], setting["search"],
            int(base_seed), int(ft_steps))


def _eval_one(payload):
    """Worker: encode one base_seed, fine-tune scales, score the test set."""
    (name, block, seed_bits, scale_bits, stages, search,
     base_seed, ft_steps) = payload
    t0 = time.perf_counter()
    codes, q = compress(_WORKER["model"], _WORKER["p"], block, seed_bits,
                        scale_bits, stages, base_seed=base_seed, search=search)
    rep = bit_report(_WORKER["model"], _WORKER["p"], codes)
    post = _WORKER["model"].evaluate(q, _WORKER["Xte"], _WORKER["yte"])["acc"]
    if ft_steps > 0:
        _, q2 = finetune_scales(_WORKER["model"], _WORKER["p"], codes,
                                _WORKER["Xtr"], _WORKER["ytr"], steps=ft_steps,
                                lr=FT_LR, seed=FT_SEED)
        ft = _WORKER["model"].evaluate(q2, _WORKER["Xte"], _WORKER["yte"])["acc"]
    else:
        ft = post
    return {
        "setting": name,
        "block": block,
        "seed_bits": seed_bits,
        "scale_bits": scale_bits,
        "stages": stages,
        "searched": search,
        "base_seed": base_seed,
        "bits_per_weight": round(float(rep["bits_per_weight"]), 5),
        "stored_bits": int(rep["stored_bits"]),
        "acc_post": float(post),
        "acc_finetuned": float(ft),
        "ft_steps": ft_steps,
        "secs": round(time.perf_counter() - t0, 3),
    }


_WORKER = {}


def _init_worker(data_tag=None, sizes=None, p_path=None):
    """Load the cached MLP and MNIST once per worker (spawn-safe)."""
    del data_tag, sizes, p_path  # reserved; workers load the same cache as main
    Xtr, ytr, Xte, yte, dname = load_mnist()
    model = MLP([Xtr.shape[1], 256, 128, 10])
    p = cached_model(f"mlp_{dname}", model,
                     lambda: train(model, model.init(INIT_SEED), Xtr, ytr,
                                   steps=TRAIN_STEPS, batch=TRAIN_BATCH, lr=TRAIN_LR))
    _WORKER.update(model=model, p=p, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, dname=dname)


def load_target():
    """Load MNIST and the cached (or freshly trained) 784-256-128-10 MLP."""
    Xtr, ytr, Xte, yte, dname = load_mnist()
    model = MLP([Xtr.shape[1], 256, 128, 10])
    p = cached_model(f"mlp_{dname}", model,
                     lambda: train(model, model.init(INIT_SEED), Xtr, ytr,
                                   steps=TRAIN_STEPS, batch=TRAIN_BATCH, lr=TRAIN_LR))
    return model, p, Xtr, ytr, Xte, yte, dname


def reproduce(setting, base_seed, ft_steps=600):
    """Rebuild one encoded, fine-tuned model and return its test metrics."""
    model, p, Xtr, ytr, Xte, yte, _ = load_target()
    codes, q = compress(model, p, setting["block"], setting["seed_bits"],
                        setting["scale_bits"], setting["stages"],
                        base_seed=base_seed, search=setting["search"])
    post = model.evaluate(q, Xte, yte)
    _, q2 = finetune_scales(model, p, codes, Xtr, ytr, steps=ft_steps,
                            lr=FT_LR, seed=FT_SEED)
    ft = model.evaluate(q2, Xte, yte)
    rep = bit_report(model, p, codes)
    return {"acc_post": post["acc"], "acc_finetuned": ft["acc"],
            "bits_per_weight": rep["bits_per_weight"],
            "stored_bits": rep["stored_bits"]}


def _pct(x):
    return f"{100 * x:.2f}%" if x is not None else "n/a"


def write_leaderboard(rows, meta, path=None):
    """Write LEADERBOARD.md from actual sweep rows. Invents no numbers."""
    path = path or (ROOT / "LEADERBOARD.md")
    by = {}
    for r in rows:
        by.setdefault(r["setting"], []).append(r)
    lines = [
        "# MNIST base-seed leaderboard",
        "",
        "This file reports a sweep of codec `base_seed` values on the MNIST",
        "MLP from [fitzyracing1/subbit](https://github.com/fitzyracing1/subbit)",
        "(784-256-128-10, 235,146 parameters). This is a companion repo; subbit",
        "itself is unchanged.",
        "For each seed the encoder searches a per-block codebook, then",
        "`finetune_scales` tunes only the scales and biases with the seeds frozen.",
        "The 0.28 bits/weight setting is the closest *searched* setting in the",
        "published table to 0.25 bits/weight.",
        "",
        "## Summary",
        "",
        "| target | bits/weight | block | seed bits | scale bits | seeds tested "
        "| best fine-tuned | median | worst | best `base_seed` "
        "| published fine-tuned (`base_seed` 0) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SETTINGS:
        name = s["name"]
        group = by.get(name, [])
        if not group:
            continue
        accs = [r["acc_finetuned"] for r in group]
        st = summarize(accs)
        best_row = max(group, key=lambda r: (r["acc_finetuned"], -r["base_seed"]))
        pub = PUBLISHED.get(name, {})
        pub_acc = pub.get("acc_finetuned")
        bpw = best_row["bits_per_weight"]
        lines.append(
            f"| {name} | {bpw} | {s['block']} | {s['seed_bits']} | {s['scale_bits']} "
            f"| {len(group)} | {_pct(st['best'])} | {_pct(st['median'])} "
            f"| {_pct(st['worst'])} | {best_row['base_seed']} "
            f"| {_pct(pub_acc)} |"
        )
    lines += [
        "",
        "## How seeds and scales are picked",
        "",
        "The trained fp32 network is fixed (initialization seed 0, 3,000 training",
        "steps, learning rate 1e-3, batch 128).  `encode` cuts each weight matrix",
        "into blocks and, for every block, looks at `K = 2**seed_bits` candidates",
        "from `PCG64([base_seed + layer_index, stage, block])`.  It keeps the",
        "candidate with the largest absolute cosine and a quantised least-squares",
        "scale.  This sweep changes only `base_seed`, which rotates the codebook.",
        "Fine-tuning uses 600 steps, learning rate 3e-3, and fine-tune seed 0,",
        "matching `benchmarks/mnist_sweep.py`.",
        "",
        "## Top seeds per setting",
        "",
    ]
    for s in SETTINGS:
        name = s["name"]
        group = sorted(by.get(name, []), key=lambda r: (-r["acc_finetuned"], r["base_seed"]))
        if not group:
            continue
        lines.append(f"### {name} bits/weight (block {s['block']}, {s['seed_bits']} seed bits)")
        lines.append("")
        lines.append("| rank | base_seed | fine-tuned accuracy | accuracy after encode, before fine-tune | seconds |")
        lines.append("|---|---|---|---|---|")
        for i, r in enumerate(group[:TOP_K], 1):
            lines.append(
                f"| {i} | {r['base_seed']} | {_pct(r['acc_finetuned'])} "
                f"| {_pct(r['acc_post'])} | {r['secs']} |"
            )
        lines.append("")
    wall = meta.get("wall_secs")
    lines += [
        "## Runtime",
        "",
        f"- Host CPUs: {meta.get('cpus', 'unknown')}",
        f"- Worker processes: {meta.get('workers', 'unknown')}",
        f"- Fine-tune steps per seed: {meta.get('ft_steps', 'unknown')}",
        f"- Wall time: {wall:.1f} seconds ({wall / 60.0:.1f} minutes)" if wall is not None
        else "- Wall time: not recorded",
        f"- Seeds requested per setting: {meta.get('seeds_requested', 'unknown')}",
        f"- Jobs completed: {meta.get('n_completed', 'unknown')}"
        + (" (stopped when the time budget was reached)" if meta.get("stopped_early") else ""),
        f"- Dataset: {meta.get('dataset', 'unknown')}",
        f"- fp32 test accuracy of the cached MLP: {_pct(meta.get('fp32_acc'))}",
        "",
        "## How to reproduce the best model from its seed",
        "",
        "From the repo root, install [subbit](https://github.com/fitzyracing1/subbit)",
        "and have MNIST plus the cached MLP in `$SUBBIT_DATA`",
        "(default `~/.cache/subbit`):",
        "",
        "```bash",
        "pip install pytest \"numpy>=1.22\" \"subbit @ git+https://github.com/fitzyracing1/subbit.git\"",
        "python benchmarks/seed_sweep.py --reproduce SETTING",
        "```",
        "",
        "Replace `SETTING` with `0.53`, `0.28`, or `0.09`.  That reloads the",
        "cached MLP, encodes it with the winning `base_seed` for that setting,",
        "fine-tunes the scales for 600 steps, and prints the test accuracy.",
        "To try any other seed:",
        "",
        "```bash",
        "python benchmarks/seed_sweep.py --reproduce 0.53 --base-seed 7",
        "```",
        "",
        "The full per-seed table is `results/seed_sweep.csv`.  Summary metadata",
        "is `results/seed_sweep.json`.  Re-run the sweep with:",
        "",
        "```bash",
        "python benchmarks/seed_sweep.py --seeds 1000 --workers 4 --budget-secs 3300",
        "```",
        "",
        "Use `--resume` to continue a partial `results/seed_sweep.jsonl` log.",
        "",
    ]
    # Fill in the actual winning-seed one-liners now that we know them.
    repro_lines = []
    for s in SETTINGS:
        group = by.get(s["name"], [])
        if not group:
            continue
        best_row = max(group, key=lambda r: (r["acc_finetuned"], -r["base_seed"]))
        repro_lines.append(
            f"- **{s['name']} bits/weight:** "
            f"`python benchmarks/seed_sweep.py --reproduce {s['name']}` "
            f"(this run's winner is `base_seed` {best_row['base_seed']}, "
            f"fine-tuned accuracy {_pct(best_row['acc_finetuned'])})."
        )
    if repro_lines:
        # Insert the concrete commands before the generic "To try any other seed"
        idx = lines.index("To try any other seed:")
        lines = lines[:idx] + repro_lines + [""] + lines[idx:]
    path.write_text("\n".join(lines) + "\n")
    return path


def _append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _load_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _done_keys(rows):
    return {(r["setting"], int(r["base_seed"]), int(r["ft_steps"])) for r in rows}


def run_sweep(settings, seeds, ft_steps, workers, budget_secs, resume, seed_start=0):
    jsonl = RESULTS / "seed_sweep.jsonl"
    if not resume and jsonl.exists():
        jsonl.unlink()
    rows = _load_jsonl(jsonl) if resume else []
    done = _done_keys(rows)
    jobs = []
    for s in range(seed_start, seed_start + seeds):
        for setting in settings:
            key = (setting["name"], s, ft_steps)
            if key not in done:
                jobs.append(_job_args(setting, s, ft_steps))
    meta = {
        "cpus": os.cpu_count(),
        "workers": workers,
        "ft_steps": ft_steps,
        "seeds_requested": seeds,
        "seed_start": seed_start,
        "budget_secs": budget_secs,
        "n_jobs": len(jobs),
        "resumed_rows": len(rows),
    }
    start = time.perf_counter()
    deadline = start + budget_secs if budget_secs and budget_secs > 0 else None
    print(f"queued {len(jobs)} jobs, {workers} workers, "
          f"budget {budget_secs}s, already have {len(rows)} rows", flush=True)
    if not jobs:
        return rows, meta
    stopped_early = False
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
    futures = {ex.submit(_eval_one, job): job for job in jobs}
    try:
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                row = fut.result()
            except Exception as e:  # pragma: no cover - worker failure
                print(f"job {job} failed: {e}", flush=True)
                continue
            rows.append(row)
            _append_jsonl(jsonl, row)
            if len(rows) % 25 == 0 or row["base_seed"] == seed_start:
                print(row, flush=True)
            if deadline is not None and time.perf_counter() >= deadline:
                stopped_early = True
                break
    finally:
        for fut in futures:
            if not fut.done():
                fut.cancel()
        ex.shutdown(wait=True, cancel_futures=True)
    meta["wall_secs"] = round(time.perf_counter() - start, 2)
    meta["stopped_early"] = stopped_early
    meta["n_completed"] = len(rows)
    return rows, meta


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=1000,
                    help="number of base_seeds per setting (starting at --seed-start)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--ft-steps", type=int, default=600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget-secs", type=int, default=3300,
                    help="stop launching new work after this many seconds (0 = no limit)")
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already in results/seed_sweep.jsonl")
    ap.add_argument("--quick", action="store_true",
                    help="2 seeds, 10 fine-tune steps, no time budget (smoke test)")
    ap.add_argument("--reproduce", metavar="SETTING",
                    help="rebuild the winning (or --base-seed) model for a setting")
    ap.add_argument("--base-seed", type=int, default=None,
                    help="with --reproduce, use this seed instead of the winner")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild CSV, JSON, and LEADERBOARD.md from results/seed_sweep.jsonl")
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    settings = SETTINGS
    if args.rebuild:
        jsonl = RESULTS / "seed_sweep.jsonl"
        if not jsonl.exists():
            sys.exit(f"missing {jsonl}")
        rows = _load_jsonl(jsonl)
        if not rows:
            sys.exit(f"{jsonl} has no rows")
        summary = RESULTS / "seed_sweep.json"
        meta = {}
        if summary.exists():
            meta = json.loads(summary.read_text()).get("meta") or {}
        # Fill any missing meta from the rows themselves.
        meta.setdefault("ft_steps", rows[0].get("ft_steps"))
        meta.setdefault("seeds_requested", None)
        meta.setdefault("cpus", os.cpu_count())
        return finalize_outputs(rows, meta, SETTINGS)

    if args.reproduce:
        name = args.reproduce
        setting = next((s for s in SETTINGS if s["name"] == name), None)
        if setting is None:
            sys.exit(f"unknown setting {name!r}; choose from {[s['name'] for s in SETTINGS]}")
        base_seed = args.base_seed
        if base_seed is None:
            summary = RESULTS / "seed_sweep.json"
            if not summary.exists():
                sys.exit("no results/seed_sweep.json; run the sweep first or pass --base-seed")
            data = json.loads(summary.read_text())
            winners = data.get("winners", {})
            if name not in winners:
                sys.exit(f"no winner recorded for {name}")
            base_seed = int(winners[name]["base_seed"])
        out = reproduce(setting, base_seed, ft_steps=args.ft_steps)
        print({"setting": name, "base_seed": base_seed, **out}, flush=True)
        return 0

    seeds = args.seeds
    ft_steps = args.ft_steps
    budget = args.budget_secs
    if args.quick:
        seeds, ft_steps, budget = 2, 10, 0

    model, p, Xtr, ytr, Xte, yte, dname = load_target()
    fp = model.evaluate(p, Xte, yte)
    print(f"{dname}: fp32 MLP {sum(v.size for v in p.values())} params, "
          f"test acc {fp['acc']:.4f}", flush=True)
    # Drop local copies so spawn workers don't pickle huge arrays from main.
    del model, p, Xtr, ytr, Xte, yte

    rows, meta = run_sweep(settings, seeds, ft_steps, args.workers, budget,
                           args.resume, seed_start=args.seed_start)
    meta["dataset"] = dname
    meta["fp32_acc"] = float(fp["acc"])
    meta["arch"] = ARCH
    meta["ft_lr"] = FT_LR
    meta["ft_seed"] = FT_SEED

    # Stable order in the CSV.
    return finalize_outputs(rows, meta, settings)

def finalize_outputs(rows, meta, settings=None):
    """Write CSV, JSON, and LEADERBOARD.md from completed rows. Invents no numbers."""
    settings = settings or SETTINGS
    rows_sorted = sorted(rows, key=lambda r: (r["setting"], r["base_seed"], r["ft_steps"]))
    if rows_sorted:
        write_csv("seed_sweep", rows_sorted)
    winners = {}
    summary_settings = []
    for s in settings:
        group = [r for r in rows_sorted if r["setting"] == s["name"]]
        st = summarize([r["acc_finetuned"] for r in group])
        post_st = summarize([r["acc_post"] for r in group])
        best = max(group, key=lambda r: (r["acc_finetuned"], -r["base_seed"])) if group else None
        if best:
            winners[s["name"]] = {
                "base_seed": best["base_seed"],
                "acc_finetuned": best["acc_finetuned"],
                "acc_post": best["acc_post"],
                "bits_per_weight": best["bits_per_weight"],
            }
        summary_settings.append({
            "setting": s["name"],
            "block": s["block"],
            "seed_bits": s["seed_bits"],
            "scale_bits": s["scale_bits"],
            "stages": s["stages"],
            "searched": s["search"],
            "n": len(group),
            "finetuned": st,
            "post": post_st,
            "published": PUBLISHED.get(s["name"]),
        })
    payload = {"meta": meta, "settings": summary_settings, "winners": winners}
    write_json("seed_sweep", payload)
    if rows_sorted:
        write_leaderboard(rows_sorted, meta)
        print("wrote", RESULTS / "seed_sweep.csv", "and", ROOT / "LEADERBOARD.md", flush=True)
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# MNIST base-seed leaderboard

This file reports a sweep of codec `base_seed` values on the MNIST
MLP from [fitzyracing1/subbit](https://github.com/fitzyracing1/subbit)
(784-256-128-10, 235,146 parameters). This is a companion repo; subbit
itself is unchanged.
For each seed the encoder searches a per-block codebook, then
`finetune_scales` tunes only the scales and biases with the seeds frozen.
The 0.28 bits/weight setting is the closest *searched* setting in the
published table to 0.25 bits/weight.

## Summary

| target | bits/weight | block | seed bits | scale bits | seeds tested | best fine-tuned | median | worst | best `base_seed` | published fine-tuned (`base_seed` 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.53 | 0.52842 | 32 | 12 | 4 | 1718 | 97.01% | 96.45% | 95.27% | 1587 | 96.03% |
| 0.28 | 0.27884 | 64 | 12 | 4 | 1719 | 94.69% | 93.56% | 91.11% | 117 | 90.97% |
| 0.09 | 0.09165 | 256 | 12 | 4 | 1718 | 88.04% | 85.58% | 81.24% | 407 | 84.81% |

## How seeds and scales are picked

The trained fp32 network is fixed (initialization seed 0, 3,000 training
steps, learning rate 1e-3, batch 128).  `encode` cuts each weight matrix
into blocks and, for every block, looks at `K = 2**seed_bits` candidates
from `PCG64([base_seed + layer_index, stage, block])`.  It keeps the
candidate with the largest absolute cosine and a quantised least-squares
scale.  This sweep changes only `base_seed`, which rotates the codebook.
Fine-tuning uses 600 steps, learning rate 3e-3, and fine-tune seed 0,
matching `benchmarks/mnist_sweep.py`.

## Top seeds per setting

### 0.53 bits/weight (block 32, 12 seed bits)

| rank | base_seed | fine-tuned accuracy | accuracy after encode, before fine-tune | seconds |
|---|---|---|---|---|
| 1 | 1587 | 97.01% | 42.68% | 4.007 |
| 2 | 305 | 96.98% | 41.76% | 3.693 |
| 3 | 951 | 96.98% | 55.99% | 1.912 |
| 4 | 93 | 96.97% | 64.68% | 3.229 |
| 5 | 1000 | 96.97% | 58.87% | 1.831 |
| 6 | 1500 | 96.97% | 53.23% | 3.157 |
| 7 | 982 | 96.96% | 47.01% | 1.841 |
| 8 | 1152 | 96.96% | 51.27% | 3.412 |
| 9 | 1182 | 96.96% | 61.71% | 3.198 |
| 10 | 249 | 96.95% | 39.44% | 3.617 |

### 0.28 bits/weight (block 64, 12 seed bits)

| rank | base_seed | fine-tuned accuracy | accuracy after encode, before fine-tune | seconds |
|---|---|---|---|---|
| 1 | 117 | 94.69% | 33.87% | 2.196 |
| 2 | 645 | 94.69% | 15.12% | 3.422 |
| 3 | 1349 | 94.67% | 18.64% | 2.005 |
| 4 | 897 | 94.66% | 22.73% | 1.631 |
| 5 | 1049 | 94.65% | 23.87% | 1.673 |
| 6 | 937 | 94.61% | 24.01% | 1.645 |
| 7 | 88 | 94.60% | 18.28% | 3.891 |
| 8 | 11 | 94.59% | 19.92% | 2.721 |
| 9 | 512 | 94.59% | 16.52% | 2.113 |
| 10 | 1277 | 94.59% | 27.28% | 2.41 |

### 0.09 bits/weight (block 256, 12 seed bits)

| rank | base_seed | fine-tuned accuracy | accuracy after encode, before fine-tune | seconds |
|---|---|---|---|---|
| 1 | 407 | 88.04% | 9.55% | 2.466 |
| 2 | 942 | 87.81% | 13.26% | 1.55 |
| 3 | 499 | 87.64% | 7.68% | 1.758 |
| 4 | 944 | 87.61% | 10.10% | 1.571 |
| 5 | 1589 | 87.59% | 9.27% | 2.184 |
| 6 | 1218 | 87.46% | 9.83% | 2.664 |
| 7 | 1256 | 87.42% | 9.37% | 2.413 |
| 8 | 390 | 87.39% | 10.54% | 2.774 |
| 9 | 789 | 87.39% | 13.77% | 2.106 |
| 10 | 827 | 87.39% | 9.82% | 1.736 |

## Runtime

- Host CPUs: 8
- Worker processes: 4
- Fine-tune steps per seed: 600
- Wall time: 3305.3 seconds (55.1 minutes)
- Seeds requested per setting: 2000
- Jobs completed: 5155 (stopped when the time budget was reached)
- Dataset: mnist
- fp32 test accuracy of the cached MLP: 97.86%

## How to reproduce the best model from its seed

From the repo root, install [subbit](https://github.com/fitzyracing1/subbit)
and have MNIST plus the cached MLP in `$SUBBIT_DATA`
(default `~/.cache/subbit`):

```bash
pip install pytest "numpy>=1.22" "subbit @ git+https://github.com/fitzyracing1/subbit.git"
python benchmarks/seed_sweep.py --reproduce SETTING
```

Replace `SETTING` with `0.53`, `0.28`, or `0.09`.  That reloads the
cached MLP, encodes it with the winning `base_seed` for that setting,
fine-tunes the scales for 600 steps, and prints the test accuracy.
- **0.53 bits/weight:** `python benchmarks/seed_sweep.py --reproduce 0.53` (this run's winner is `base_seed` 1587, fine-tuned accuracy 97.01%).
- **0.28 bits/weight:** `python benchmarks/seed_sweep.py --reproduce 0.28` (this run's winner is `base_seed` 117, fine-tuned accuracy 94.69%).
- **0.09 bits/weight:** `python benchmarks/seed_sweep.py --reproduce 0.09` (this run's winner is `base_seed` 407, fine-tuned accuracy 88.04%).

To try any other seed:

```bash
python benchmarks/seed_sweep.py --reproduce 0.53 --base-seed 7
```

The full per-seed table is `results/seed_sweep.csv`.  Summary metadata
is `results/seed_sweep.json`.  Re-run the sweep with:

```bash
python benchmarks/seed_sweep.py --seeds 1000 --workers 4 --budget-secs 3300
```

Use `--resume` to continue a partial `results/seed_sweep.jsonl` log.


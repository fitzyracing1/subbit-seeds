# subbit-seeds

A companion to [fitzyracing1/subbit](https://github.com/fitzyracing1/subbit)
(MIT). This repo does not change subbit. It runs a sweep of subbit's codec
`base_seed` values on the published MNIST MLP (784-256-128-10, 235,146
parameters) at 0.09, 0.28, and 0.53 bits per weight, then records the winning
seeds and the accuracy distribution.

0.28 bits/weight (block 64, 12 seed bits) is the closest *searched* setting in
subbit's published table to 0.25 bits/weight.

The leaderboard from the first sweep is in [LEADERBOARD.md](LEADERBOARD.md).
Raw per-seed numbers are in `results/seed_sweep.csv`.

## How seeds and scales are picked

subbit cuts each trained weight matrix into blocks. For every block it searches
`K = 2**seed_bits` candidates from
`PCG64([base_seed + layer_index, stage, block])`, keeps the one with the
largest absolute cosine, and stores a quantised scale. This sweep leaves the
trained network, block size, and bit widths fixed, and only changes
`base_seed`. After encoding, `finetune_scales` tunes the scales and biases for
600 steps with the seeds frozen, matching `benchmarks/mnist_sweep.py` in
subbit.

## Run a sweep

```bash
pip install pytest "numpy>=1.22" "subbit @ git+https://github.com/fitzyracing1/subbit.git"
# MNIST and the cached MLP live in $SUBBIT_DATA (default ~/.cache/subbit)
python benchmarks/seed_sweep.py --seeds 2000 --workers 4 --budget-secs 3300
python benchmarks/seed_sweep.py --reproduce 0.53    # rebuild that setting's winner
```

`--resume` continues a partial `results/seed_sweep.jsonl` log.
`--rebuild` rewrites the CSV, JSON, and leaderboard from that log.

## Tests

```bash
pytest -q
```

CI runs the offline tests only. It does not re-run the hour-long sweep.

MIT licensed. Copyright (c) 2026 Joshua Almeida.

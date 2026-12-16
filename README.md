# Distributed Trainer

Research scaffold for **distributed / subnetwork neural network training** baselines.

| Baseline | Strategy | Module |
|---|---|---|
| **Baseline 1** | Conventional full-network SGD | `distributed_trainer.training.full_sgd` |
| **Baseline 2** | Independent Subnetwork Training (IST) | `distributed_trainer.training.ist` |

Later experiment slots (KD, synthetic gradients, curvature critics) can plug into the same trainer / metrics interfaces.

## Features

- PyTorch training with automatic CUDA / MPS / CPU device selection
- Image + text dataset downloaders (CIFAR-10, MNIST, Fashion-MNIST, AG News, IMDB, …)
- Local metric & gradient visualization via **TensorBoard** (+ optional matplotlib dumps)
- Gradient alignment tracking (cosine similarity of applied updates vs. full gradients)
- Metrics indexed by samples seen, optimizer steps, and synchronisation rounds
- Pydantic-validated YAML configs and a Typer CLI

## Install

Use the cross-platform installer — it picks the right PyTorch backend for the host:

| Host | Backend |
|---|---|
| Windows / Linux + NVIDIA | CUDA wheels from pytorch.org (`cu128`, …) |
| macOS Apple Silicon | Default macOS PyPI wheel (**MPS**) |
| No GPU / macOS Intel | CPU |

**Do not** start with plain `pip install torch` on Windows/Linux NVIDIA boxes: PyPI often
gives a CPU-only wheel (`2.x.x+cpu`) even when `nvidia-smi` works. On macOS, never pass
`--cuda` (PyTorch has no CUDA builds for Darwin).

```bash
cd distributed_trainer
python install.py --dev
```

Same entry point on Windows, macOS, and Linux. Logic lives in
`distributed_trainer/bootstrap.py` (also runnable as
`python -m distributed_trainer.bootstrap` after the package is on `PYTHONPATH`).

| Flag | Effect |
|---|---|
| `--dev` | Also install pytest / ruff / mypy |
| `--cpu` | Force CPU torch |
| `--cuda 12.8` | Force CUDA wheel family (Linux/Windows only) |
| `--skip-project` | Only (re)install torch/torchvision |

Repair torch in an existing env:

```bash
python install.py --skip-project
# or:
python -m distributed_trainer setup-torch
```

Verify:

```bash
python -m distributed_trainer device-info
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())"
```

NVIDIA hosts should show a `+cu*` build and `cuda=True`. Apple Silicon should show `mps=True`.

## Quick start

```bash
# Download a dataset
dtrain download --dataset cifar10 --data-dir ./data

# Baseline 1 — full-network SGD
dtrain train --config configs/baseline1_full_sgd.yaml

# Baseline 2 — Independent Subnetwork Training
dtrain train --config configs/baseline2_ist.yaml

# Visualize locally
tensorboard --logdir ./runs
```

## Project layout

```
distributed_trainer/
├── cli.py                 # Typer CLI (train, download, evaluate, device-info)
├── config/                # Pydantic experiment schema
├── data/                  # Dataset registry + image/text downloaders
├── models/                # MLP / CNN registries used by baselines
├── training/              # BaseTrainer, FullSGDTrainer, ISTTrainer, subnet utils
├── metrics/               # MetricTracker, GradientProbe (norms, alignment)
└── viz/                   # TensorBoardLogger, matplotlib helpers
```

## Configuration sketch

```yaml
experiment:
  name: baseline1_cifar10
  strategy: full_sgd          # full_sgd | ist
  seed: 42
  output_dir: ./runs

data:
  name: cifar10
  root: ./data
  batch_size: 128
  num_workers: 4

model:
  name: simple_cnn
  num_classes: 10

optim:
  name: sgd
  lr: 0.1
  momentum: 0.9
  weight_decay: 5.0e-4

train:
  epochs: 10
  log_every: 50
  grad_probe_every: 100

ist:                          # used when strategy == ist
  num_workers: 4
  # subnet_fraction: 0.25     # defaults to 1 / num_workers (disjoint partition)
  local_steps: 10
  seed: 42
  rescale: true
```

## How Baseline 2 (IST) works

Workers are simulated one after another on a single GPU, but each behaves as
if it ran on its own machine. Every round:

1. Hidden units of each IST layer pair (declared per model via
   `ist_layer_pairs`) are randomly partitioned across workers.
2. The global model is snapshotted.
3. Each worker restores the snapshot, builds a **fresh optimizer**, and trains
   its subnetwork for `local_steps` steps. Kept activations are scaled by
   `width / kept` so the reassembled network sees the same input magnitude.
4. Results are merged: a worker's hidden-unit rows (and the matching input
   columns of the next layer) come from that worker; shared parameters
   (conv features, classifier bias, …) and BatchNorm statistics are averaged.

An IST epoch consumes the same number of training samples as a full-SGD epoch.

## Training budgets

Strategies spend compute differently, so every metric is logged against three
budgets:

| Budget | Full SGD | IST |
|---|---|---|
| `samples_seen` | batch size per step | summed across workers |
| `optimizer_steps` | 1 per step | summed across workers |
| `rounds` (synchronisations) | 1 per step | 1 per partition/train/merge cycle |

TensorBoard's default x-axis is optimizer steps; the same tags are repeated
under `by_samples/` and `by_rounds/`. Every logged value is also appended with
all three counters to `runs/<name>/metrics.jsonl` for offline analysis.

## Metrics & gradients

During training the logger records:

- `train/step_loss`, `train/step_accuracy`, `epoch/train_*`, `val/loss`, `val/accuracy`
- `grad/global_norm` and per-parameter gradient histograms
- `grad/round_update_alignment` — cosine between the update actually applied
  and the full-network gradient at the starting weights. For IST that is the
  merged round update; for full SGD it is the net update over
  `train.update_window_steps` steps (default: `ist.num_workers * ist.local_steps`,
  i.e. the samples of one IST round), so the two are directly comparable.
- `grad/minibatch_alignment` (full SGD only) — one mini-batch gradient vs. the
  reference gradient: the noise floor of ordinary SGD.

The reference gradient averages `train.grad_probe_batches` batches drawn from a
dedicated loader. Probing restores BatchNorm buffers and RNG state, so turning
it on or off does not change training. Probes fire every
`train.grad_probe_every` optimizer steps.

Open TensorBoard on `./runs` to inspect scalars and gradient histograms.

## License

MIT

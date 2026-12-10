# Contributing to kagigata

**English** | [日本語](CONTRIBUTING.ja.md)

Thanks for looking. Commit in small steps, push often, and let the pull request be the unit of
review. The rules below are not style preferences — each one exists because something went wrong
without it, and CI enforces most of them.

The design documents (`docs/`, `PROGRESS.md`, `CLAUDE.md`) are written in Japanese. This file and
[`README.md`](README.md) are the English entry points. **Read `PROGRESS.md` first**: it is the
product's memory, and it records the current state, the recent changes and the open items.

## Everything runs inside the official image

Build it once and prefix commands with `scripts/in_docker.sh`:

```bash
docker build -t kagigata:dev -f docker/Dockerfile .
scripts/in_docker.sh python -m pytest -q
```

The reason is not convenience: the versions of the scientific stack decide the numbers this tool
produces, so a local environment that differs silently changes results. The wrapper mounts the
working tree at `/work` and puts it ahead of the copy baked into the image, so the code you just
edited is the code that gets tested.

On a shared machine, **use only GPUs that are free** — `kagigata doctor` lists them, and `--gpus`
takes host numbers while `--gpu-ids` takes the renumbered ones inside the container.

## Before you push

```bash
scripts/in_docker.sh python -m pytest -q                        # tests/unit, CPU only, no MD
scripts/lint.sh                                                 # ruff check + format
scripts/in_docker.sh python scripts/check_readme_pair.py        # README.md <-> README.ja.md
scripts/in_docker.sh python scripts/check_config_docs.py        # defaults <-> docs/configuration.md
scripts/in_docker.sh python scripts/check_module_size.py        # 600-line cap
scripts/in_docker.sh python scripts/check_layering.py           # import direction
```

**Read each command's own exit code.** A pipe such as `pytest | tail` reports the status of the
last stage and hides the failure. Note also that `scripts/lint.sh` checks `src tests scripts`
while CI additionally runs ruff over `spikes` and `docker`, so a clean local lint can still fail
the `harness` job.

GPU tests run only where there are GPUs, and never in CI:

```bash
scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q
scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda
```

## What CI enforces

- **`harness`** — ruff check and format, the module-size cap, the layering rules and the EN/JA
  README pairing. About a minute, no dependencies installed.
- **`unit`** — builds the environment from the committed lock, installs with `--no-deps`, runs
  `tests/unit`, then checks that `doctor` and `schema` still emit well-formed reports and that the
  defaults match `docs/configuration.md` byte for byte.
- **`image`** — the official image builds with `--build-arg WITH_CUPOTENTIAL=0` and `doctor` runs
  inside it. Nothing is pushed to a registry; cuPotential's binaries are NVIDIA proprietary and
  are never fetched in CI.

GitHub's runners have no GPU, so `doctor --require-cuda` and `tests/gpu` are run by hand.

## Structural constraints

- **One module caps at 600 lines** (`scripts/check_module_size.py`). When you hit it, split the
  module rather than exempting it; a neighbouring project let one file reach 4,700 lines, which is
  why the cap is mechanical.
- **`stages/*` never import each other.** Dependencies point downward only, to `analysis`,
  `engines`, `prep`, `frame`, `pharm`, `stats`, `io` and `config`; and lower layers never import
  `runner/*` or `cli`.
- **stdout has exactly one exit: `jsonio.emit`.** One JSON object per invocation, with logs,
  progress and errors on stderr, and no interactive prompts ever. ruff's `T20` forbids `print`
  everywhere except that module — that single exemption is the mechanism, so do not widen it.
- **Exit codes come from `errors.ExitCode`** and are part of the published contract, as is the
  column order of the output CSV (frozen by name in `tests/unit/test_output_schema.py`).

## Tests

- Keep the tests that defend current behaviour against a **concrete** regression. Necessary and
  sufficient, not maximal. Do not restate in a test a check the code already performs when it
  reads its configuration.
- Test **observable outcomes**: the round trip into the reference frame (within 0.1 Å), a refusal
  that writes nothing, the same directory state from every entry point, interruption and
  resumption at each write point.
- `pytest` (default selection: `tests/unit`) **must pass on a CPU-only machine with no GPU** —
  that is what CI runs. `tests/gpu` carries the `gpu` and `multigpu` markers; `physical` marks
  long physical validation.
- Verdicts depend only on the code under test, never on wall-clock time, speed ratios or runner
  load. Use fixed seeds. Timings are recorded as diagnostics and decide nothing.
- **A regression test must fail against the unfixed code.** Confirm that once, before you fix it.
- Analysis numbers are pinned. A change that moves them needs `ANALYSIS_VERSION` or
  `RANKING_VERSION` bumped (`src/kagigata/io/versions.py`) and the fixtures regenerated.
- Removing a feature removes its tests and helpers too. Moving a file is not coverage.

## Documentation

- **`README.md` and `README.ja.md` must change in the same commit.** CI compares heading levels,
  table rows, bullet counts and code blocks, and fails on drift, because the failure it catches is
  real: one language's readers silently get stale information. `CONTRIBUTING.md` and
  `CONTRIBUTING.ja.md` are *not* machine-checked — keep them in step by hand.
- `docs/configuration.md` carries the defaults block byte-identical to the code. Change one and
  you must change the other.
- `docs/protocol.md` defines what the score may and may not claim. It is deliberately
  conservative: the ranking is about persistence and reproducibility in the simulation, never
  about binding free energy. Do not add language that implies otherwise.

## Two sharp edges worth knowing

- **ProLIF names interactions from the ligand's point of view.** `HBDonor` means the ligand
  donates, and it returns two ligand atoms — the donor heavy atom and its hydrogen — so the
  pharmacophore point must be the heavy atom; a centroid lands over 0.3 Å off toward the hydrogen.
  `tests/unit/test_prolif_conventions.py` pins both facts to the ProLIF version.
- **Whether a GPU is free is not decided by `nvidia-smi` alone.** Utilisation reads 0% between
  kernels and sticks at 100% after an Xid, and inside a container processes in other PID
  namespaces are invisible. The signals kept are visible foreign jobs and free VRAM, with a
  per-GPU lock file for what cannot be seen — which is why the guard is doubled.

# kagigata

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

**English** | [日本語](README.ja.md)

kagigata finds which interactions actually matter in a protein–ligand complex, by running MD and
reading the trajectory, and reports the pharmacophore each one demands of the ligand — its type
and its **3D position in the coordinate frame of the input PDB**. The output is a design
constraint you can use directly, not a picture you have to interpret.

The name means "key mould" (鍵型): it takes a cast of the key that the binding site wants. The
companion tool [kagiana](https://github.com/ytworks/kagiana) ("keyhole") screens a SMILES library
against such a cast, and `kagigata report --query` writes the feature-point CSV that its
`pharm3d --pharmacophore` reads unchanged.

The command line is built for programs rather than people: one JSON object per invocation on
stdout, everything else on stderr, stable exit codes, no interactive prompts, and a `schema`
command that describes the whole contract so an agent can use it without reading this file.

> **Status: M0.** The environment, the CLI skeleton and `doctor` are done and verified on real
> hardware. The product itself — input validation, docking, MD, fingerprinting, ranking, output —
> is not written yet. See [Verification status](#verification-status) and `PROGRESS.md`.

## Two use cases

**Small molecule.** A CSV gives a receptor PDB, a ligand SMILES and a docking box
(`ID,PDB,SMILES,X,Y,Z,DX,DY,DZ`). kagigata docks with AutoDock Vina, clusters the top poses so
each MD run tests a genuinely different binding hypothesis, runs MD on each, and ranks the
interactions it sees.

**Protein–protein.** A CSV gives a complex PDB and which chains to treat as the ligand
(`ID,PDB,LIGAND_CHAINS`). There is one pose, so the pipeline starts at MD. Everything from MD
onward is shared with the small-molecule path.

**Snapshot (no MD).** A CSV gives a complex and no simulation is run: kagigata analyses the one
structure you hand it (`ID,PDB,LIGAND_CHAINS` for a complex, or `ID,PDB,LIGAND_SDF` for a receptor
plus an already-posed ligand). It adds hydrogens, moves no heavy atom, and reads the single frame
with the same tail. **No GPU, seconds per row.** What it cannot do is the point: occupancy,
confidence intervals, lifetimes, reproducibility, tiers and `score` are all **blank, and blank
means "not measured", not zero**. Importance comes from a separate geometric score with its own
version constant, and the output CSV carries a different claims paragraph in its header.

## Running one

**One CSV row is one ligand.** That is the usual case; extra rows are for batches.

```csv
ID,PDB,SMILES,X,Y,Z,DX,DY,DZ
tryp1,receptor.pdb,NC(=[NH2+])c1ccccc1,-1.76,14.46,16.92,20,20,20
```

```bash
# See the cost before committing to it. Writes only plan.json
scripts/in_docker.sh --gpus 6,7 kagigata run --mode small-molecule \
  --input my_input.csv --output runs/tryp --gpu-ids 0,1 --dry-run
#   -> 4 jobs / 400 ns / 1.5 h / 0.22 GB of disk
#      (defaults: top 4 poses x 1 replica each x 100 ns; 4.4 h on stock OpenMM)

# Run it
scripts/in_docker.sh --gpus 6,7 kagigata run --mode small-molecule \
  --input my_input.csv --output runs/tryp --gpu-ids 0,1

kagigata status --output runs/tryp     # side-effect free; progress and ETA
```

Results land **per row** in `runs/tryp/rows/<ID>/exports/`: `pharmacophores.csv` (one row per
interaction), `pharmacophores.pml`, `pharmacophores.html`, `kagiana_query.csv` and
`query_map.csv` (maps each query point back to its contact, residue and atoms).
**Coordinates are in the input PDB's
frame**, so loading the `.pml` over the input PDB confirms them visually in ten seconds.

Most CSVs under `examples/` override `MD_NS` and `REPLICAS` to keep validation runs short, so
running one as-is computes less than the defaults — check the `--dry-run` numbers. The newer
ones (`glp1r_tirzepatide`, `gipr_tirzepatide`) leave those columns empty and run at the
defaults; pass `--ns` to shorten them. Passing a flag that contradicts a filled column is
refused rather than silently resolved.

**Give SMILES in its pH 7.4 protonation state.** Make the `[NH2+]` above neutral and the Asp189
salt bridge is reported as a hydrogen bond instead (protonation is an assumption, not a result —
see `docs/protocol.md`).

## Output

One row per important interaction, ordered by tier and then score:

- the protein-side residue number and residue type, and the atoms involved
- the interaction type, and its sub-type where that changes the geometry (face-to-face versus
  edge-to-face stacking imply different ring placement)
- **the pharmacophore the ligand must provide** — named with RDKit feature families (`Donor`,
  `Acceptor`, `Aromatic`, `Hydrophobe`, `LumpedHydrophobe`, `PosIonizable`, `NegIonizable`,
  `ZnBinder`) so the row drops straight into kagiana. A hydrophobic contact with a ring or a
  chain is reported as `LumpedHydrophobe`, the family the fdef uses for the group as a whole:
  the point is then the group's own centre and does not wander between the atoms that
  happened to touch in a given frame
- **where it must sit**: `x, y, z` in the input PDB frame, a tolerance radius, a spread, and a
  direction vector where one is defined (a ring normal, an H-bond vector)
- **every metric the ranking used**: occupancy with a block-bootstrap confidence interval,
  reproducibility across poses and replicas, Kaplan–Meier lifetimes, geometric quality,
  positional precision, and the convergence check that compares the first and second half of
  each run

Alongside it: `provenance.json` (versions, seeds, every cutoff, the score formula),
`pharmacophores.pml` (a PyMOL script that drops the features onto the input PDB — the fastest way
to see that the coordinates landed in the pocket), `kagiana_query.csv`, and `frames.parquet`,
from which every statistic can be recomputed without re-running MD.

### Looking at it

**`pharmacophores.html` is one file you double-click.** It overlays the target, the ligand and
**every extracted pharmacophore** in 3D, coloured by feature family, and it is the only output in
which a small molecule's ligand is visible at all: a docked ligand is not in the input PDB, so
the `.pml` shows the receptor alone. The structures and the points are embedded in the page, so
it keeps working when you move or send the `exports/` directory — the `reference_pdb` column is a
relative path and depends on the working directory. Nothing to install: only 3Dmol.js is fetched
from a CDN when you open it, and if that fails the page says so instead of showing an empty box.

The page is built to be driven rather than read: pick the binding mode, switch tiers and feature
families off and on, drag the occupancy threshold, show or hide the alternative point definitions
and the candidates that were never observed. The table below the viewer sorts by any column, and
clicking a row flies to that point and labels it. `frame_verdict` is a banner across the top, so
a RED run tells you not to trust the coordinates before you read anything else. There is a
**PNG で保存** button for the 3D view.

For small molecules the page also carries a LigPlot-style 2D interaction diagram built with
ProLIF's `LigNetwork`, **one edge per primary CSV row, its width the occupancy**; it is also
written beside the page as `lignetwork.pose_<n>.html`. Note what it is and is not: `LigNetwork`
produces interactive HTML, not an image, and pulls vis-network from a CDN. ProLIF's `save_png()`
only works inside a notebook, so to get that diagram as a file you right-click it. Residue labels
are built by kagigata rather than ProLIF, because its own path reads them from the subset
topology, where insertion codes are dropped and negative residue numbers become 9999.

Both are written by `run` and can be added to an existing run afterwards, without re-reading any
trajectory:

```bash
kagigata report --output runs/tryp --viewer --lignetwork
```

### What the ranking does and does not claim

The score ranks **how persistent and reproducible a contact is in the simulation**. That is a
proxy for importance, not a measurement of a contribution to binding free energy; there is no
energetic term in it at all. A buried charged interaction at 60% occupancy can matter more than a
hydrophobic contact at 95%. Fixed-charge force fields systematically under-stabilise π-stacking
and cation–π and over-stabilise salt bridges, so **ranking across interaction types is not
supportable** — that is why the output leads with a tier and a rank within type, ships every input
metric as its own column, and versions the formula. Treat the columns as the product and the
composite as a convenience.

## Requirements

- Linux, NVIDIA GPU, and a driver new enough for the pinned CUDA runtime
- [micromamba](https://mamba.readthedocs.io/) or Docker

The scientific stack (OpenMM, RDKit, ProLIF, MDAnalysis, AutoDock Vina, Meeko, OpenFF) comes from
conda-forge; it is not installable from PyPI alone, because OpenMM has no CUDA-enabled wheel.

## Installation

```bash
micromamba create -y -n kagigata -f docker/conda-linux-64.lock
micromamba run -n kagigata python -m pip install --no-deps -e .
micromamba run -n kagigata kagigata doctor --require-cuda --gpu-ids 6,7
```

Build from the committed lock, not from `environment.yml`: a fresh solve moves versions, and
`cuda-version` moving above what the driver supports is a real failure mode (see
[Verification status](#verification-status)).

Docker:

```bash
docker build -t kagigata:dev -f docker/Dockerfile .
scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda --gpu-ids 0,1
```

Inside a container started with `--gpus '"device=6,7"'` those two cards are numbered 0 and 1, so
the `--gpu-ids` you pass inside differs from the one outside. kagigata therefore records GPU
identity as a UUID everywhere, never as an index.

## Choosing GPUs

`resources.gpu_ids` has **no default**, and `run` refuses to start without it. A plausible default
such as `0,1` would collide with whatever else is on the machine. Ask `doctor` which cards are
free:

```bash
kagigata doctor --format json | jq '.checks[] | select(.name=="gpus") | .detail.suggested_gpu_ids'
```

A card another job is using is refused by default, with that job's PID named in the error.
`--allow-busy-gpus` overrides it, and the override is recorded in the run manifest.

## CLI

```
kagigata [--format json|text] [--progress none|jsonl|text] [--debug] [--no-color]
  doctor    [--require-cuda] [--gpu-ids IDS]
  schema    list | cli | errors | doctor | ...
  version
```

`run`, `validate`, `status`, `analyze`, `rank`, `report` and `gc` are planned; see `PROGRESS.md`.

Exit codes: `0` success, `1` unexpected or total failure, `2` usage or input error (nothing was
computed and nothing was written), `3` partial success (results were written; read `n_failed`),
`4` environment not ready, `5` resource refused, `6` run-directory conflict, `7` scientifically
empty, `130` interrupted and resumable. `kagigata schema errors` prints the table with each code's
meaning.

The JSON shape is identical on success and on partial failure, so one parser is enough.

## Development

Run everything inside the official image (`scripts/in_docker.sh`), so the versions that decide the
numbers are the pinned ones.

```bash
scripts/in_docker.sh python -m pytest -q          # tests/unit, CPU only, no MD
scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q
scripts/lint.sh
```

`tests/unit` runs on a machine with no GPU and never runs MD; that is what CI runs. `CLAUDE.md`
has the house rules and the test policy.

## Verification status

What has actually been run, as opposed to written:

| Area | Status |
|---|---|
| CLI contract (stdout purity, exit codes, `schema`) | **verified.** 482 tests in `tests/unit` pass on CPU alone in 33 s |
| GPU pool resolution, `CUDA_VISIBLE_DEVICES` semantics | tested against synthetic machines |
| OpenMM on CUDA (sm_120, driver 595.99.02) | **verified: 10 steps integrated, finite energy** |
| cuPotential backend | **verified: 2.9× faster than stock, energies agree to 0.01%** |
| MD throughput | **measured: 3300 ns/day (cuPotential) / 1139 (stock) at 49k atoms** |
| ProLIF donor/acceptor convention and atom indexing | **verified against ProLIF 2.2.3** |
| Vina 1.2.7 Python bindings | **verified on real runs** (maps reused per receptor+box) |
| Docker image | **built; all development and validation ran inside it.** The deliverable is `docker/Dockerfile` + `conda-linux-64.lock`; the image itself is not distributed (`docs/LICENSING.md`) |
| Membrane option (lipid bilayer) | **verified on a real run** (glycophorin A dimer) |
| Docking, MD, fingerprinting, ranking, output | **both routes run end to end.** Five validation systems recover their known answers (`docs/validation.md`) |

Two findings are worth repeating because they would not show up in an import check:

**A health check that does not run at production scale is not a health check.** We diagnosed the
same symptom three times: `import openmm` succeeds, but creating a context fails with
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. `doctor` built a real context and integrated ten steps from
the start — but **that system was 64 atoms in a 4 nm box, which is too small.** OpenMM does not
compile its neighbour-list kernels for small boxes and atom counts, so NVRTC is barely exercised
(measured: the same 64 atoms in an 8 nm box *does* fail). Because the probe passed, we judged the
environment healthy and **committed a wrong CUDA pin twice.** The probe now runs at production
scale (3,000 atoms, 8 nm box) and has been confirmed to fail on the configuration it missed.

The resolution is that **the CUDA components are deliberately pinned to different versions**:
`cuda-nvrtc` at 13.2 to match the driver, with `libcufft` 12.4 and `libnvjitlink` 13.4 as
cuPotential requires. Aligning them either way breaks one side — all-13.2 cannot install
cuPotential, all-13.4 breaks stock OpenMM. The history is in `docker/environment.yml`; the
breakdown that settled it is in `src/kagigata/_cuda_probe.py`.

**cuPotential is 2.9× faster than stock OpenMM here**, measured on a 49k-atom system: 3300 versus
1139 ns/day, with potential energies agreeing to 0.01%. It is the default MD backend, with stock
OpenMM as the fallback. It comes from NVIDIA's GitHub release rather than conda-forge, so the
Dockerfile pins its version and SHA256.

**ProLIF names interactions from the ligand's point of view.** `HBDonor` means the ligand donates.
For `HBDonor` it returns two ligand atoms — the donor heavy atom and its hydrogen — so the
pharmacophore point must be the heavy atom; a centroid lands over 0.3 Å off toward the hydrogen.
`tests/unit/test_prolif_conventions.py` pins both facts to the ProLIF version.

## License

Apache-2.0. See [LICENSE](LICENSE).

kagigata is for internal use and **no container image is distributed** — the deliverable is the
build definition under `docker/`, which you build yourself. That removes the distribution question
entirely.

If you ever do decide to distribute an image, read `docs/LICENSING.md` first. Measured licenses
differ from what you might assume: ProLIF 2.2.3 is **Apache-2.0** and MDAnalysis 2.11 is
**LGPL-3.0+**, not GPL. The binding constraint is **cuPotential**, whose `libcupo*.so` are NVIDIA
proprietary and cannot be redistributed; `--build-arg WITH_CUPOTENTIAL=0` builds without them.

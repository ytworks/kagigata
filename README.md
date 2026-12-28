# kagigata

[![CI](https://github.com/ytworks/kagigata/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/kagigata/actions/workflows/ci.yml)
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
command that prints the whole contract.

> **Validation status.** The three new controls cover nine 100 ns trajectories saved
> every 10 ps. The older study covered five protein–protein systems saved every 500 ps.
> Two had RED coordinate diagnostics. See [validation details](docs/validation.md).

## What it does

**Small molecule.** A CSV row gives a receptor PDB, a ligand SMILES and a docking box. kagigata
docks with AutoDock Vina, clusters the top poses so each MD run tests a genuinely different
binding hypothesis, runs MD on each, and ranks the interactions it sees.

**Protein–protein.** A CSV row gives a complex PDB and which chains to treat as the ligand. There
is one pose, so the pipeline starts at MD. Everything from MD onward is shared.

**Snapshot (no MD).** A CSV row gives a complex — or a receptor plus an already-posed ligand — and
no simulation is run. kagigata adds hydrogens, moves no heavy atom, and reads that single structure
as one frame through the same tail. **No GPU, seconds per row.** What it cannot claim is the point:
occupancy, confidence intervals, lifetimes, reproducibility, tiers and `score` are all **blank, and
blank means "not measured", not zero**. Importance comes from a separate geometric score with its
own version constant, and the CSV header carries a different claims paragraph.

| Mode | Required columns | Optional columns |
|---|---|---|
| `--mode small-molecule` | `ID,PDB,SMILES,X,Y,Z,DX,DY,DZ` | `CHAIN,REF_LIGAND,COFACTOR,N_POSES,MD_NS,REPLICAS,NOTES` |
| `--mode ppi` | `ID,PDB,LIGAND_CHAINS` | `RECEPTOR_CHAINS,LIGAND_RESID_RANGE,COFACTOR,MD_NS,REPLICAS,NOTES` |
| `--mode snapshot` | `ID,PDB` ＋ `LIGAND_SDF` **or** `LIGAND_CHAINS` | `RECEPTOR_CHAINS,LIGAND_RESID_RANGE,COFACTOR,NOTES` |

Residue names in `COFACTOR` are case-insensitive. Chain IDs are case-sensitive. Equilibration
restrains selected input metals and trajectories retain them. Both exclude ions added during
solvation. If an older trajectory lacks a selected metal, repeat the original `run` with
`--force-rerun md` only if the prepared system contains the metal and, for small molecules,
the saved poses include its chain. Start in a new output directory if the prepared system
lacks the metal or if a metal-only chain such as `M` is missing from `receptor_chains` in
the saved `docking.json` or `pose.json`.

`--mode snapshot` runs no MD, so it takes none of the MD columns — writing `MD_NS`, `REPLICAS`,
`N_POSES`, `CHAIN` or `SMILES` is refused rather than ignored, and exactly one of `LIGAND_SDF`
(a posed ligand outside the input PDB) or `LIGAND_CHAINS` (a chain inside it) is required.

`X,Y,Z` is the centre of the docking box and `DX,DY,DZ` its edge lengths, in Å. `--mode` is always
required — it is never guessed from the header. `kagigata validate` reports every problem in a CSV
in one pass, without computing or writing anything.

## Installation

- Linux, an NVIDIA GPU, and a driver new enough for the pinned CUDA runtime
- [micromamba](https://mamba.readthedocs.io/) or Docker

```bash
micromamba create -y -n kagigata -f docker/conda-linux-64.lock
micromamba run -n kagigata python -m pip install --no-deps -e .
micromamba run -n kagigata kagigata doctor --require-cuda --gpu-ids 0,1
```

**Build from the committed lock, not from `environment.yml`.** A fresh solve moves versions, and
the CUDA components here are deliberately pinned to *different* versions — aligning them either
way breaks one of stock OpenMM and the cuPotential plugin (`docker/environment.yml` has the
history, `src/kagigata/_cuda_probe.py` the breakdown that settled it). There is no PyPI package:
the scientific stack (OpenMM, RDKit, ProLIF, MDAnalysis, AutoDock Vina, Meeko, OpenFF, AmberTools)
comes from conda-forge because OpenMM has no CUDA-enabled wheel, so `pip install --no-deps -e .`
on top of that environment is the only supported pip step.

```bash
docker build -t kagigata:dev -f docker/Dockerfile .
scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda --gpu-ids 0,1
```

`--gpus` takes **host** GPU numbers; inside a container started with `--gpus '"device=6,7"'` those
two cards are renumbered 0 and 1, which is what `--gpu-ids` must use. Because an index means
different things on each side, kagigata records GPU identity as a UUID everywhere. No image is
published — you build it yourself.

## Quickstart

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

`resources.gpu_ids` has **no default** and `run` refuses to start without it, because a plausible
default such as `0,1` collides with whatever else is on the machine. A card another job is using
is refused with that job's PID named in the error; `--allow-busy-gpus` overrides it and the
override is recorded in the run manifest. `kagigata doctor` lists the free cards.

Most CSVs under `examples/` override `MD_NS` and `REPLICAS` to keep validation runs short, so
running one as-is computes less than the defaults — check the `--dry-run` numbers. A flag that
contradicts a filled column is refused rather than silently resolved.

**Give SMILES in its pH 7.4 protonation state.** Make the `[NH2+]` above neutral and the Asp189
salt bridge is reported as a hydrogen bond instead — protonation is an assumption, not a result
([`docs/protocol.md`](docs/protocol.md)).

## Output

Each input row writes to `runs/tryp/rows/<ID>/exports/`. The 120 columns in
`pharmacophores.csv` describe one interaction and subsite per row. MD rows follow
`rank`, snapshot rows follow `snapshot_rank`, and alternatives follow their primary.
`flags` is a JSON array. `occupancy_per_run` is a JSON object for MD and blank for snapshots.

```text
# kagigata pharmacophores.csv
# analysis_version=46 ranking_version=4
# coord_frame=input_pdb
```

- the protein-side residue number and residue type, and the atoms involved
- the interaction type, and its sub-type where that changes the geometry (face-to-face versus
  edge-to-face stacking imply different ring placement)
- **the pharmacophore the ligand must provide** — `pharmacophore_type`, an RDKit feature family
  (`Donor`, `Acceptor`, `Aromatic`, `Hydrophobe`, `LumpedHydrophobe`, `PosIonizable`,
  `NegIonizable`, `ZnBinder`), so the row drops straight into kagiana. A hydrophobic contact with a
  ring or a chain is `LumpedHydrophobe`, the family the fdef gives the whole group, so the point is
  the group's own centre and does not wander between whichever atoms touched in a given frame
- **where it must sit** — `x, y, z` in the input PDB frame, the tolerance radius `r68`, a spread,
  a direction vector where one is defined (a ring normal, an H-bond vector), and
  `local_frame_rmsd` / `frame_verdict` for how well that frame was recovered
- **every metric the ranking used** — `occupancy` with a block-bootstrap lower bound
  (`occupancy_ci95_lo`, `n_eff`), `reproducibility` across poses and replicas, Kaplan–Meier
  lifetimes, geometric quality, positional precision, the five score components, and
  `ambiguous_protonation_nearby` where a neighbouring His or Asp was assumed

Alongside it: `provenance.json` (versions, seeds, every cutoff, the score formula),
`pharmacophores.pml` (a PyMOL script that drops the features onto the input PDB — the fastest way
to see the coordinates landed in the pocket), `pharmacophores.html`, `kagiana_query.csv` and
`query_map.csv`. The four query columns are `feature_type,X,Y,Z`. The map links each point
to its source and carries the tolerance in Å and direction, when available.
`frames.parquet` records contacts. Repeating detection requires the original trajectories.

### Looking at it

**`pharmacophores.html` is one file you double-click.** It overlays the target, the ligand and
every extracted pharmacophore in 3D, and it is the only output in which a small molecule's ligand
is visible at all — a docked ligand is not in the input PDB, so the `.pml` shows the receptor
alone. Structures and points are embedded, so it survives moving or sending `exports/`; only
3Dmol.js is fetched from a CDN. It is built to be driven rather than read: pick the binding mode,
switch tiers and families off and on, drag the occupancy threshold, sort and click through the
table. `frame_verdict` is a banner across the top, so a RED run says so before you read anything
else. For small molecules the page also carries a LigPlot-style 2D diagram from ProLIF's
`LigNetwork`. Edges group contacts by residue, interaction and displayed ligand atom or ring.
Width represents measured or estimated occupancy for MD and is constant for snapshots.

Both are written by `run`, and can be added to a finished run without re-reading any trajectory:

```bash
kagigata report --output runs/tryp --viewer --lignetwork
```

### What the ranking claims, and what it does not

The score ranks **how persistent and reproducible a contact is in the simulation**. That is a
proxy for importance, not a measurement of a contribution to binding free energy; there is no
energetic term in it at all, and MM-GBSA is out of scope. A buried charged interaction at 60%
occupancy can matter more than a hydrophobic contact at 95%. Fixed-charge force fields
systematically under-stabilise π-stacking and cation–π and over-stabilise salt bridges, so
**ranking across interaction types is not supportable** — which is why the output leads with a
tier and a rank within type, ships every input metric as its own column, and versions the formula.
**The columns are the product; the composite score is a convenience.**

## Validation

At the default 10 ps interval, the trypsin positive control recovered the Asp189 salt bridge
in pose 0 at rank 1 (`core`, occupancy 1.000, lower 95% confidence bound 0.741134).
The mapped point was 2.89 Å from Asp189 OD1. None of the four neutral benzamide poses
produced that salt bridge. The negative PPI control had 53 primary rows and no `core` contacts.
Each pose had one 100 ns trajectory. See [measurements and limitations](docs/validation.md#controls-10ps).

These historical PPI results used one 100 ns replica and **500 ps between frames**
(200 frames, 50 times the default interval). The original checks covered contact recovery.
The updated checks also require the correct chemistry and 3D geometry. The historical
summary omits the GIPR Gln19 result. Full-length controls at 10 ps are listed in
[the validation protocol](docs/validation.md).

| System | Known answer | Measured | `frame_verdict` |
|---|---|---|---|
| barnase–barstar | Asp39 ↔ Arg83 | **rank 1 `core`**, `Anionic`, occupancy 1.00 | AMBER (1.14 Å) |
| Glycophorin A (membrane) | Ile76 ↔ Ile76 | **rank 2 `core`**, `Hydrophobic`, 0.80 | AMBER (1.24 Å) |
| 7JQD (PAC1R) | Phe7 / Trp35 / Arg8 | **rank 1 / 3 / 4 `core`**, 1.00 / 1.00 / 0.93 | AMBER (1.72 Å) |
| GLP-1R + tirzepatide | Arg190 ↔ Glu3 | **rank 1 `core`**, occupancy 1.00 | RED (3.33 Å) |
| GIPR + tirzepatide | Tyr145 ↔ Glu3, Tyr141 ↔ Phe6 | **rank 2 / 5 `core`**, 0.995 / 0.98 | RED (2.35 Å) |

What did not come back belongs here too: Glycophorin A's second contact (Ile91 ↔ Ile91) did not
persist at 100 ns, and 7JQD's crystallographic Asp12 H-bond holds only 10% of the time and lands
in `marginal`. The two GPCR systems are RED because the peptide shifts relative to the receptor
over 100 ns — the rankings are unaffected, since occupancy, lifetime and reproducibility are
measured in MD's own frame, but **their exported coordinates are displaced by that much**. With
one replica, `reproducibility` falls back to time blocks and `sigma_between_run` is empty.
Throughput at 49k atoms: 3300 ns/day on cuPotential against 1139 on stock OpenMM, potential
energies agreeing to 0.01%.

## CLI

Global options come **before** the subcommand; click rejects them afterwards with exit 2.

```text
kagigata [--format json|text] [--progress none|jsonl|text] [--debug] [--no-color] <command>

  doctor     inspect the environment: GPUs with UUIDs, a real OpenMM CUDA context, modules, disk
  validate   check an input CSV; computes nothing, writes nothing
  run        run the whole workflow        [--gpu-ids is required and has no default]
  status     the run's current state; writes nothing, takes no lock, safe to poll
  inspect    the breakdown of what came out (tiers, interaction types, empty columns)
  analyze    re-analyze from trajectories already on disk, without re-running MD
  rank       re-rank without re-running MD; --weights overrides the five score weights
  report     rewrite by-products only: --pymol, --query, --viewer, --lignetwork
  gc         delete intermediates; never touches the output CSV or the by-products
  cancel     ask a running run to stop (sends SIGINT); idempotent
  stage      run exactly one stage, e.g. one MD job (this is what the supervisor spawns)
  schema     print the contract itself as JSON Schema; --list names what is available
  version    the version, machine-readable
```

Exit codes: `0` success, `1` unexpected or total failure, `2` usage or input error (nothing was
computed and nothing was written), `3` partial success (results were written; read `n_failed`),
`4` environment not ready, `5` resource refused, `6` run-directory conflict, `7` scientifically
empty, `130` interrupted and resumable. `kagigata schema errors` prints each code's meaning, and
the JSON shape is identical on success and on partial failure, so one parser is enough.

**To resume an interrupted forced run**, use the same input, settings and row selection,
omitting both `--force-rerun md` and `--no-resume`. Resume first if reanalysis or cleanup
returns exit code 6 because attempts are waiting to be archived. Reducing the replica count
moves surplus replicas to `previous.*/rows/` under the output directory. For older runs
that did not record reset instructions for later rows, check `status` and the job logs.
Use `--rows ID --force-rerun md` only for rows confirmed to have missed the rerun.

## Documentation

**The documents below are in Japanese**; this README and `CONTRIBUTING.md` are the English entry
points.

- [`docs/protocol.md`](docs/protocol.md) — the method, and what the score can and cannot claim
- [`docs/configuration.md`](docs/configuration.md) — every setting with its rationale; a unit test
  keeps the defaults block byte-identical to the code
- [`docs/validation.md`](docs/validation.md) — the validation systems, their expected values, and
  the bugs each one found
- [`docs/LICENSING.md`](docs/LICENSING.md) — dependency licenses
- `PROGRESS.md` — the running record of what changed and why

## Development

Run everything inside the official image, so the versions that decide the numbers are the pinned
ones. [`CONTRIBUTING.md`](CONTRIBUTING.md) has the house rules, the test policy and the structural
constraints CI enforces.

```bash
scripts/in_docker.sh python -m pytest -q          # tests/unit, no GPU required
scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q
scripts/lint.sh
```

## License

Apache-2.0. See [LICENSE](LICENSE).

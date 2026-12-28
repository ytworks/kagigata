#!/usr/bin/env bash
# Run inside the production environment. GPU IDs refer to devices visible there.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || -z "$1" || ( $# -eq 2 && "$2" != "--dry-run" ) ]]; then
    echo "usage: scripts/validate_100ns.sh GPU_IDS [--dry-run]" >&2
    exit 2
fi
runs=()
for system in trypsin decoy negative; do
    mode=small-molecule
    if [[ "$system" == negative ]]; then mode=ppi; fi
    output="runs/val100_${system}_10ps"
    runs+=("$output")
    kagigata run --mode "$mode" --input "examples/validation100/$system.csv" \
        --output "$output" --gpu-ids "$1" "${@:2}"
done
if [[ $# -eq 1 ]]; then
    python scripts/compare_validation.py --require-default-sampling "${runs[@]}"
fi

#!/usr/bin/env bash
# Run from the repository root. No dataset downloads or external logging.
set -euo pipefail
profile=${1:-smoke}
equation=${2:-burgers}
case "$equation" in
    heat|advection|burgers|allen-cahn|kdv|ns2d) ;;
    *) echo "Unsupported equation $equation" >&2; exit 2 ;;
esac
case "$profile" in
    smoke)
        data=(--size 32 --steps 4 --substeps 32 --train 10 --val 4 --test 4)
        fit=(--modes 7 --params 4096 --updates 2 --batch 2 --seeds 0)
        sizes=(5 10)
        grid=(--steps 2 4 8 --refinements 0 1 2)
        resolution=16
        ;;
    full)
        data=(--steps 16 --substeps 16 --train 100 --val 16 --test 24)
        modes=17
        resolution=32
        if [[ "$equation" == ns2d ]]; then
            modes=25
            resolution=16
        fi
        fit=(--modes "$modes" --params 16384 --updates 500 --batch 4 --seeds 0 1 2)
        sizes=(5 10 25 50 100)
        grid=(--steps 4 8 16 32 64 --refinements 0 1 2 4 8)
        ;;
    *) echo "Usage: bash scripts/study.sh [smoke|full] [equation]" >&2; exit 2 ;;
esac
root="runs/$profile/$equation"
fixed="datasets/$profile/$equation-fixed.npz"
varied="datasets/$profile/$equation-varying.npz"
if [[ ! -f "$fixed" ]]; then
    python -m faprop data "$fixed" --equation "$equation" "${data[@]}"
fi
if [[ ! -f "$varied" ]]; then
    python -m faprop data "$varied" --equation "$equation" "${data[@]}" --varying
fi
fit+=(--resolution "$resolution")
python -m faprop train "$fixed" "${fit[@]}" --models 0 A B C F G --out "$root/architecture"
python -m faprop train "$varied" "${fit[@]}" --models A C D E --out "$root/systems"
python -m faprop train "$fixed" "${fit[@]}" --suite solvers --out "$root/solvers"
python -m faprop train "$fixed" "${fit[@]}" --suite low-data --sizes "${sizes[@]}" --out "$root/low-data"
checkpoints=("$root"/architecture/C-*-funcattn-hauto-bauto/best.pt)
python -m faprop sweep "$fixed" "${checkpoints[@]}" "${grid[@]}" --out "$root/refinement"
python -m faprop sweep "$fixed" "${checkpoints[@]}" --equal-calls 24 --out "$root/equal-calls"
python -m faprop sweep "$fixed" "${checkpoints[@]}" --native --resolutions "$resolution" "$((2*resolution))" --out "$root/meshes"
python -m faprop sweep "$fixed" "${checkpoints[@]}" --native --irregular --out "$root/irregular"
echo "Finished. Each study under $root has scores.csv and summary.csv."

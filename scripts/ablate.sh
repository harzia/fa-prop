#!/usr/bin/env bash
# Run one controlled study. Extra training arguments can shorten a pilot.
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: bash scripts/ablate.sh {attention|ns2d|mesh} DATA OUT [train arguments or C checkpoints]" >&2
    exit 2
fi
suite=$1
data=$2
out=$3
shift 3
train=(python -m faprop train "$data" --seeds 0 1 2)
case "$suite" in
    attention)
        "${train[@]}" --models A G C H --out "$out/identity" "$@"
        "${train[@]}" --models C H --fa-init matched --out "$out/matched" "$@"
        for ridge in 0.02 0.002 0.0002; do
            "${train[@]}" --models C H --fa-prior zero --fa-ridge "$ridge" --out "$out/zero-$ridge" "$@"
        done
        for norm in rms layer; do
            "${train[@]}" --models C H --fa-prior zero --fa-norm "$norm" --out "$out/zero-$norm" "$@"
        done
        ;;
    ns2d)
        for modes in 25 49 81; do
            args=(--modes "$modes" --resolution 16 --params 65536)
            "${train[@]}" "${args[@]}" --models A G SSNO --out "$out/m$modes-controls" "$@"
            for rank in 16 32 64; do
                if (( rank <= modes )); then
                    "${train[@]}" "${args[@]}" --models C H --fa-rank "$rank" --out "$out/m$modes-r$rank" "$@"
                fi
            done
        done
        ;;
    mesh)
        if (( $# == 0 )); then
            echo "Pass the trained propagator checkpoints after OUT" >&2
            exit 2
        fi
        sweep=(python -m faprop sweep "$data" "$@" --native --irregular --mesh-seeds 298 299 300)
        for grid in observed training; do
            for quad in uniform auto; do
                for ridge in 0 1e-6; do
                    "${sweep[@]}" --integration-grid "$grid" --quadrature "$quad" --projection-ridge "$ridge" --out "$out/$grid-$quad-$ridge"
                done
            done
        done
        "${sweep[@]}" --fourier-transfer --out "$out/fourier"
        ;;
    *)
        echo "Choose attention, ns2d or mesh" >&2
        exit 2
        ;;
esac

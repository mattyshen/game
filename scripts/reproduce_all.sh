#!/usr/bin/env bash
# Run every experiment of the paper and draw its figure.
#
#   bash scripts/reproduce_all.sh            # sequential
#   JOBS=8 bash scripts/reproduce_all.sh     # 8 (sweep value, seed) cells in parallel
#
# BirdSet and Neuropixels need extra data / dependencies (see README) and are
# skipped with a message when those are missing.
set -uo pipefail
cd "$(dirname "$0")/.."

JOBS="${JOBS:-1}"
# One BLAS thread per worker: the matrices are small enough that threaded SVDs
# do not help, and oversubscription with --jobs is very slow.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

run() {
    echo "=== $1 ==="
    python -m game.run --config "configs/$1.yaml" --jobs "$JOBS" --resume || echo "!!! $1 did not finish"
}

run synthetic_clustering    # Figure 3
run missing_metadata        # Figure 8
run movielens_global        # Figure 2(a)
run movielens_block         # Figure 2(b)
run movielens_mislabel      # Figure 2(c)
run birdset                 # Figure 4
JOBS=1; run neuropixels     # Figure 5 (GPU; one cell at a time)
python scripts/neuropixels_dynamics.py --config configs/neuropixels.yaml \
    || echo "!!! neuropixels dynamics figure did not finish"   # Figure 6

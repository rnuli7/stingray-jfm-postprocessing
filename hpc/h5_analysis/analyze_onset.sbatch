#!/usr/bin/env bash
#SBATCH --job-name=stingray-h5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=stingray-h5-%j.out

set -euo pipefail

: "${REPO_DIR:?Set REPO_DIR to the post-processing repository}"
: "${CASE_DIR:?Set CASE_DIR to the frequency simulation directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a writable analysis directory}"

ENV_PREFIX="${ENV_PREFIX:-$HOME/.conda/envs/stingray-h5}"
FRAME_START="${FRAME_START:-130}"
FRAME_END="${FRAME_END:-210}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"
DATA_SUBDIR="${DATA_SUBDIR:-DATA}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg

"$ENV_PREFIX/bin/stingray-h5-diagnostics" analyze \
    --data "$CASE_DIR/$DATA_SUBDIR" \
    --grid "$CASE_DIR/GRID.IN" \
    --kinematics "$CASE_DIR/KINEMATICS.TXT" \
    --rigid-root "$CASE_DIR/RESTART_RIGID" \
    --output-dir "$OUTPUT_DIR" \
    --frame-start "$FRAME_START" \
    --frame-end "$FRAME_END" \
    --stride "$FRAME_STRIDE"

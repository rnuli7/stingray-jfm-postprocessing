#!/usr/bin/env bash
#SBATCH --job-name=stingray-loads
#SBATCH --account=ONRDC37792433
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=stingray-loads-%j.out
#
# Surface-loading ParaView state, renders and draft figure for one or more P3D frames.
# Runs scripts/build_surface_loading_state.py (pvpython, offscreen) once per step, then
# scripts/compose_surface_loading_figure.py on its render manifest.
#
# Settings are environment variables; sbatch passes the submitting shell's environment to
# the job, so set them on the command line:
#
#   STEPS="100" sbatch hpc/paraview/build_surface_loading.sbatch
#   STEPS="100 110 120" BUILD_ARGS="--pressure-limit 0.5 --ventral-up tail" \
#       sbatch --time=08:00:00 hpc/paraview/build_surface_loading.sbatch
#
# Directives above can be overridden the same way (sbatch --qos=debug --time=01:00:00 ...).
# Use the account/QOS that work for your salloc.
#
# Per step, in $WORK_DIR/P3D<step>/:
#   loads_P3D<step>.pvsm            state for the GUI (references the volume by absolute path)
#   loads_P3D<step>.json            totals, FORCE1.TXT check, settings
#   build.log                       builder output with elapsed-time stamps
#   renders/                        key images, clean panels, render manifest (RENDER=1)
#   P3D<step>_surface_loading.pdf   draft figure, + .png preview (COMPOSE=1)
# The state and JSON are written before any rendering, so they survive a render failure.

set -euo pipefail

REPO_DIR="${REPO_DIR:-/p/home/rnuli95/stingray-jfm-postprocessing}"
CASE_DIR="${CASE_DIR:-/p/work2/rnuli95/rerun_fixed/freq_v2}"
WORK_DIR="${WORK_DIR:-/p/work2/rnuli95/rerun_fixed/paper_figures/loads}"
BASE_STATE="${BASE_STATE:-$WORK_DIR/wake.pvsm}"
STEPS="${STEPS:-100}"                 # P3D step numbers, space separated
BUILD_ARGS="${BUILD_ARGS:-}"          # extra builder options, e.g. "--pressure-limit 0.5"
RENDER="${RENDER:-1}"                 # 0: state + JSON only (no OpenGL needed)
COMPOSE="${COMPOSE:-1}"               # 1: draft PDF figure after rendering
PVPYTHON="${PVPYTHON:-pvpython}"      # ParaView 5.13.3 pvpython
PARAVIEW_MODULE="${PARAVIEW_MODULE:-}"  # e.g. a ParaView module name, if pvpython is not on PATH
COMPOSE_PYTHON="${COMPOSE_PYTHON:-$PVPYTHON}"  # any Python with matplotlib; pvpython bundles it
# Opt-in only if rendering fails: picks the OpenGL backend in Linux builds that support
# runtime selection (vtkEGLRenderWindow or vtkOSOpenGLRenderWindow). Untested on this system.
PV_OPENGL_WINDOW="${PV_OPENGL_WINDOW:-}"

BUILDER="$REPO_DIR/scripts/build_surface_loading_state.py"
COMPOSER="$REPO_DIR/scripts/compose_surface_loading_figure.py"

if [[ -n "$PARAVIEW_MODULE" ]]; then
    module load "$PARAVIEW_MODULE"
fi
unset DISPLAY  # compute nodes have no X server; never try to open a window
if [[ -n "$PV_OPENGL_WINDOW" ]]; then
    export VTK_DEFAULT_OPENGL_WINDOW="$PV_OPENGL_WINDOW"
fi

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "  cores: $(nproc 2>/dev/null || echo '?')   memory: $(free -g 2>/dev/null | awk '/^Mem:/ {print $2 " GB"}')"
echo "  pvpython: $(command -v "$PVPYTHON" || echo "NOT FOUND: $PVPYTHON")"
echo "  REPO_DIR=$REPO_DIR"
echo "  CASE_DIR=$CASE_DIR"
echo "  WORK_DIR=$WORK_DIR"
echo "  BASE_STATE=$BASE_STATE"
echo "  STEPS=$STEPS   RENDER=$RENDER   COMPOSE=$COMPOSE   BUILD_ARGS=$BUILD_ARGS"

# ---- check everything before spending node time
missing=0
command -v "$PVPYTHON" >/dev/null || { echo "pvpython not found; load ParaView or set PVPYTHON/PARAVIEW_MODULE" >&2; missing=1; }
for f in "$BUILDER" "$BASE_STATE"; do
    [[ -f "$f" ]] || { echo "missing: $f" >&2; missing=1; }
done
if [[ "$COMPOSE" == 1 && ! -f "$COMPOSER" ]]; then
    echo "missing: $COMPOSER" >&2
    missing=1
fi
for step in $STEPS; do
    tag=$(printf 'P3D%08d' "$((10#$step))")
    [[ -f "$CASE_DIR/INSTANTANEOUS/VTK_P3D/$tag.vtk" ]] \
        || { echo "missing: $CASE_DIR/INSTANTANEOUS/VTK_P3D/$tag.vtk" >&2; missing=1; }
done
(( missing == 0 )) || exit 1
"$PVPYTHON" --version 2>/dev/null | head -1 || true

read -r -a extra <<< "$BUILD_ARGS"
failed=()
for step in $STEPS; do
    tag=$(printf 'P3D%08d' "$((10#$step))")
    out="$WORK_DIR/$tag"
    mkdir -p "$out"
    args=(--base-state "$BASE_STATE"
          --data "$CASE_DIR/INSTANTANEOUS/VTK_P3D/$tag.vtk"
          --save-state "$out/loads_$tag.pvsm"
          --summary-json "$out/loads_$tag.json")
    [[ "$RENDER" == 1 ]] && args+=(--render-dir "$out/renders")
    args+=(${extra[@]+"${extra[@]}"})  # empty-array safe under set -u in older bash

    echo
    echo "[$(stamp)] ===== $tag ====="
    start=$SECONDS
    if "$PVPYTHON" --force-offscreen-rendering "$BUILDER" "${args[@]}" 2>&1 | tee "$out/build.log"; then
        echo "[$(stamp)] $tag built in $((SECONDS - start)) s"
    else
        echo "[$(stamp)] $tag FAILED after $((SECONDS - start)) s; see $out/build.log" >&2
        [[ -f "$out/loads_$tag.pvsm" ]] && echo "  (the state was saved before the failure: $out/loads_$tag.pvsm)" >&2
        failed+=("$tag")
        continue
    fi

    manifest="$out/renders/${tag}_render_manifest.json"
    if [[ "$RENDER" == 1 && "$COMPOSE" == 1 && -f "$manifest" ]]; then
        if MPLBACKEND=Agg "$COMPOSE_PYTHON" "$COMPOSER" "$manifest" --totals \
                --out "$out/${tag}_surface_loading.pdf" 2>&1 | tee -a "$out/build.log"; then
            echo "[$(stamp)] $tag figure: $out/${tag}_surface_loading.pdf"
        else
            echo "[$(stamp)] $tag: figure composition failed (renders are kept)" >&2
        fi
    fi
done

echo
if (( ${#failed[@]} )); then
    echo "[$(stamp)] done; FAILED: ${failed[*]}" >&2
    exit 1
fi
echo "[$(stamp)] done: $STEPS"

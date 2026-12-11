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
# Rendering on compute nodes. ParaView 5.13 fixes its OpenGL backend at build time, and the
# standard Linux build renders through X (GLX), which compute nodes do not have. Before any
# step, the job renders a 64x64 test image with each of these and uses the first that works:
#   1. HEADLESS_PVPYTHON, if set (an EGL or OSMesa ParaView build)
#   2. PVPYTHON as it is (works if that build is EGL/OSMesa)
#   3. an EGL/OSMesa/headless pvpython installed next to PVPYTHON or in $HOME
#   4. xvfb-run, then Xvfb (a virtual X server), if the node has them
# If none renders, the job still builds every state and summary JSON, skips the images, and
# exits with status 2.
#
# Frame time: pvpython on the cluster has no h5py, so the job reads T from DATA/V<step>.H5
# with the repo's stingray-h5 environment (hpc/h5_analysis/setup_env.sh) and passes --time.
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
HEADLESS_PVPYTHON="${HEADLESS_PVPYTHON:-}"  # optional EGL/OSMesa pvpython, tried first
H5_PYTHON="${H5_PYTHON:-}"            # Python with h5py for the frame time (default: stingray-h5)
COMPOSE_PYTHON="${COMPOSE_PYTHON:-}"  # Python with matplotlib (default: stingray-h5, else pvpython)
PROBE_TIMEOUT="${PROBE_TIMEOUT:-300}"  # seconds allowed for each test render

BUILDER="$REPO_DIR/scripts/build_surface_loading_state.py"
COMPOSER="$REPO_DIR/scripts/compose_surface_loading_figure.py"

if [[ -n "$PARAVIEW_MODULE" ]]; then
    module load "$PARAVIEW_MODULE"
fi
unset DISPLAY  # compute nodes have no X server; Xvfb below sets its own
ulimit -c 0    # a renderer that aborts must not write a multi-GB core file into WORK_DIR

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
with_timeout() {  # with_timeout SECONDS cmd ...
    local seconds=$1
    shift
    if command -v timeout >/dev/null; then timeout "$seconds" "$@"; else "$@"; fi
}
can_import() {  # can_import PYTHON module ...
    local py=$1
    shift
    [[ -x "$py" ]] && "$py" -I -c "import $(IFS=,; echo "$*")" >/dev/null 2>&1
}

# ---- helper Python (h5py for the frame time, matplotlib + yaml for the figure style)
if [[ -z "$H5_PYTHON" ]]; then
    for candidate in "$HOME/miniforge3/envs/stingray-h5/bin/python" \
                     "$HOME/.conda/envs/stingray-h5/bin/python"; do
        if can_import "$candidate" h5py numpy; then H5_PYTHON=$candidate; break; fi
    done
fi
if [[ -z "$COMPOSE_PYTHON" ]]; then
    if [[ -n "$H5_PYTHON" ]] && can_import "$H5_PYTHON" matplotlib; then
        COMPOSE_PYTHON=$H5_PYTHON
    else
        COMPOSE_PYTHON=$PVPYTHON
    fi
fi
COMPOSE_CMD=("$COMPOSE_PYTHON")
# -I keeps a ParaView module's PYTHONPATH out of a conda Python; pvpython takes no -I
[[ "$COMPOSE_PYTHON" == "$H5_PYTHON" ]] && COMPOSE_CMD+=(-I)

echo "[$(stamp)] job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "  cores: $(nproc 2>/dev/null || echo '?')   memory: $(free -g 2>/dev/null | awk '/^Mem:/ {print $2 " GB"}')"
echo "  pvpython: $(command -v "$PVPYTHON" || echo "NOT FOUND: $PVPYTHON")"
echo "  h5 python: ${H5_PYTHON:-none (frame time falls back to 0.01 x step)}"
echo "  compose python: $COMPOSE_PYTHON"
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

# ---- choose how to render: a 64x64 test image with each candidate, first success wins
XVFB_PID=""
probe_dir=""
cleanup() {
    if [[ -n "$XVFB_PID" ]]; then kill "$XVFB_PID" 2>/dev/null || true; fi
    if [[ -n "$probe_dir" ]]; then rm -rf "$probe_dir"; fi
}
trap cleanup EXIT

PV_USED=$PVPYTHON
RUN=("$PVPYTHON" --force-offscreen-rendering)
render_unavailable=0
if [[ "$RENDER" == 1 ]]; then
    probe_dir=$(mktemp -d "${TMPDIR:-/tmp}/loads_probe.XXXXXX")
    cat > "$probe_dir/probe.py" <<'EOF'
import sys
import paraview.simple as pvs
view = pvs.CreateRenderView()
view.ViewSize = [64, 64]
pvs.Show(pvs.Sphere(), view)
pvs.Render(view)
try:
    caps = view.GetRenderWindow().ReportCapabilities()
    print(" | ".join(l.strip() for l in caps.splitlines() if l.startswith("OpenGL ")))
except Exception:
    pass
pvs.SaveScreenshot(sys.argv[1], view, ImageResolution=[64, 64])
EOF
    probe() {  # probe LABEL cmd ...   (the command runs probe.py)
        local label=$1 png="$probe_dir/probe.png" rc=0 why
        shift
        rm -f "$png"
        echo "  trying $label ..."
        with_timeout "$PROBE_TIMEOUT" "$@" "$probe_dir/probe.py" "$png" >"$probe_dir/probe.log" 2>&1 || rc=$?
        if (( rc == 0 )) && [[ -s "$png" ]]; then
            echo "  -> renders: $label"
            grep -m1 '^OpenGL ' "$probe_dir/probe.log" | sed 's/^/     /' || true
            return 0
        fi
        if (( rc == 124 )); then
            why="no image after $PROBE_TIMEOUT s"
        else
            why=$(tr -d '\033' < "$probe_dir/probe.log" | sed 's/\[[0-9;]*m//g' \
                  | grep -m1 -iE 'ERR\||error|abort|cannot|unable|fail' || true)
            [[ -n "$why" ]] || why="exit $rc: $(tail -n 1 "$probe_dir/probe.log")"
        fi
        echo "     no: ${why:0:200}"
        return 1
    }
    headless_builds() {  # EGL/OSMesa pvpython next to PVPYTHON's install, or in $HOME
        local pv root candidate dir
        pv=$(command -v "$PVPYTHON") || return 0
        root=$(cd "$(dirname "$pv")/.." && pwd -P)
        for candidate in "$(dirname "$root")"/*/bin/pvpython "$root"/*/bin/pvpython "$HOME"/*/bin/pvpython; do
            [[ -x "$candidate" ]] || continue
            dir=$(cd "$(dirname "$candidate")/.." && pwd -P)
            [[ "$dir" == "$root" ]] && continue
            case "$(basename "$dir" | tr '[:upper:]' '[:lower:]')" in
                *osmesa*|*egl*|*headless*) echo "$candidate" ;;
            esac
        done
    }
    start_xvfb() {
        command -v Xvfb >/dev/null || return 1
        local n
        for n in $((100 + ${SLURM_JOB_ID:-$$} % 800)) $((900 + RANDOM % 90)); do
            [[ -e "/tmp/.X$n-lock" ]] && continue
            Xvfb ":$n" -screen 0 4096x4096x24 -nolisten tcp >"$probe_dir/xvfb.log" 2>&1 &
            XVFB_PID=$!
            sleep 3
            if kill -0 "$XVFB_PID" 2>/dev/null; then
                export DISPLAY=":$n"
                return 0
            fi
            XVFB_PID=""
        done
        return 1
    }

    echo
    echo "[$(stamp)] choosing a renderer (no X display on this node)"
    chosen=""
    if [[ -n "$HEADLESS_PVPYTHON" ]] \
            && probe "HEADLESS_PVPYTHON=$HEADLESS_PVPYTHON" "$HEADLESS_PVPYTHON" --force-offscreen-rendering; then
        PV_USED=$HEADLESS_PVPYTHON
        chosen=$HEADLESS_PVPYTHON
    fi
    if [[ -z "$chosen" ]] && probe "$PVPYTHON offscreen" "$PVPYTHON" --force-offscreen-rendering; then
        chosen="$PVPYTHON offscreen"
    fi
    if [[ -z "$chosen" ]]; then
        while read -r candidate; do
            [[ -n "$candidate" ]] || continue
            if probe "$candidate" "$candidate" --force-offscreen-rendering; then
                PV_USED=$candidate
                chosen=$candidate
                break
            fi
        done < <(headless_builds)
    fi
    RUN=("$PV_USED" --force-offscreen-rendering)
    if [[ -z "$chosen" ]] && command -v xvfb-run >/dev/null \
            && probe "xvfb-run" xvfb-run -a -s "-screen 0 4096x4096x24" "$PVPYTHON" --force-offscreen-rendering; then
        RUN=(xvfb-run -a -s "-screen 0 4096x4096x24" "$PVPYTHON" --force-offscreen-rendering)
        chosen="xvfb-run"
    fi
    if [[ -z "$chosen" ]] && start_xvfb; then
        if probe "Xvfb on $DISPLAY" "$PVPYTHON" --force-offscreen-rendering; then
            chosen="Xvfb on $DISPLAY"
        else
            kill "$XVFB_PID" 2>/dev/null || true
            XVFB_PID=""
            unset DISPLAY
        fi
    fi

    if [[ -z "$chosen" ]]; then
        command -v xvfb-run >/dev/null || command -v Xvfb >/dev/null || echo "  (no xvfb-run or Xvfb on this node)"
        cat <<EOF

  NO RENDERER WORKS ON THIS NODE: building states and summaries only, no images.
  Give the job a headless ParaView 5.13.3 (EGL or OSMesa build) and resubmit:
      HEADLESS_PVPYTHON=/path/to/headless/bin/pvpython STEPS="$STEPS" sbatch ...
  It is found automatically if it sits next to $(command -v "$PVPYTHON")
  or in \$HOME, with osmesa, egl or headless in its folder name.
EOF
        RENDER=0
        render_unavailable=1
    else
        echo "[$(stamp)] rendering with: $chosen"
        "$PV_USED" --version 2>/dev/null | head -1 | grep -q '5\.13' \
            || echo "  WARNING: $PV_USED is not ParaView 5.13; the base state was saved with 5.13.3" >&2
    fi
    rm -rf "$probe_dir"
    probe_dir=""
fi

# ---- frame time from DATA/V<step>.H5 (pvpython has no h5py)
frame_time() {
    local h5="$CASE_DIR/DATA/V$1.H5"
    [[ -n "$H5_PYTHON" && -f "$h5" ]] || return 0
    "$H5_PYTHON" -I -c 'import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    print(repr(float(np.ravel(f["T"][...])[0])))' "$h5" 2>/dev/null || true
}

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

    echo
    echo "[$(stamp)] ===== $tag ====="
    if [[ " $BUILD_ARGS " != *" --time "* ]]; then
        t=$(frame_time "${tag#P3D}")
        if [[ -n "$t" ]]; then
            args+=(--time "$t")
            echo "  frame time T = $t from $CASE_DIR/DATA/V${tag#P3D}.H5"
        fi
    fi
    args+=(${extra[@]+"${extra[@]}"})  # empty-array safe under set -u in older bash

    start=$SECONDS
    if "${RUN[@]}" "$BUILDER" "${args[@]}" 2>&1 | tee "$out/build.log"; then
        echo "[$(stamp)] $tag built in $((SECONDS - start)) s"
    else
        echo "[$(stamp)] $tag FAILED after $((SECONDS - start)) s; see $out/build.log" >&2
        [[ -f "$out/loads_$tag.pvsm" ]] && echo "  (the state was saved before the failure: $out/loads_$tag.pvsm)" >&2
        failed+=("$tag")
        continue
    fi

    manifest="$out/renders/${tag}_render_manifest.json"
    if [[ "$RENDER" == 1 && "$COMPOSE" == 1 && -f "$manifest" ]]; then
        if MPLBACKEND=Agg "${COMPOSE_CMD[@]}" "$COMPOSER" "$manifest" --totals \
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
if (( render_unavailable )); then
    echo "[$(stamp)] done: $STEPS (states and summaries only; NO IMAGES, no renderer on this node)" >&2
    exit 2
fi
echo "[$(stamp)] done: $STEPS"

#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MINIFORGE="${MINIFORGE:-$HOME/miniforge3}"
ENV_NAME="${ENV_NAME:-stingray-h5}"
ENV_PREFIX="${ENV_PREFIX:-$MINIFORGE/envs/$ENV_NAME}"

if [[ ! -f "$MINIFORGE/etc/profile.d/conda.sh" ]]; then
    echo "Miniforge was not found at $MINIFORGE." >&2
    echo "Set MINIFORGE to the installation used by Surface_Features." >&2
    exit 1
fi

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
# shellcheck disable=SC1091
source "$MINIFORGE/etc/profile.d/conda.sh"

if [[ -x "$ENV_PREFIX/bin/python" ]]; then
    conda env update --prefix "$ENV_PREFIX" --file "$REPO_DIR/environment.yml" --prune
else
    conda env create --prefix "$ENV_PREFIX" --file "$REPO_DIR/environment.yml"
fi

"$ENV_PREFIX/bin/python" -m pip install --no-deps --no-build-isolation --editable "$REPO_DIR"
"$ENV_PREFIX/bin/python" -m pytest -q \
    "$REPO_DIR/tests/test_h5_diagnostics.py" \
    "$REPO_DIR/tests/test_surface_loading.py"

printf 'Environment ready: %s\n' "$ENV_PREFIX"

#!/bin/bash
# Launch `herdr` with `~/.local/bin` ahead of $CONDA_PREFIX/bin on PATH: the
# prefix holds the raw `pi` binary, which would shadow the ~/.local/bin/pi
# wrapper and make `pi` in a pane skip the sandbox and its argument handling.
# The real herdr binary is resolved before the reorder, otherwise `exec herdr`
# would re-enter the ~/.local/bin/herdr symlink forever.
set -o errexit
set -o nounset

# Runs before $CONDA_PREFIX is stripped from PATH.
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/herdr" ]; then
    bash "$(dirname "${BASH_SOURCE[0]}")/inject-herdr-file-viewer.sh" || true
fi

HERDR_BIN="$(command -v herdr)"

# Strip $CONDA_PREFIX/bin so `pi` in a pane resolves the wrapper, not the raw binary.
if [ -n "${CONDA_PREFIX:-}" ]; then
  _strip=":$CONDA_PREFIX/bin:"
  _path=":$PATH:"
  _path="${_path//"$_strip"/:}"
  _path="${_path#:}"
  PATH="${_path%:}"
  unset _strip _path
fi
# Panes inherit this environment; keep the pixi env out of the shells they run.
while IFS= read -r var; do
  unset "$var"
done < <(env | grep -oE '^(PIXI_|CONDA_)[^=]+')
unset INIT_CWD XML_CATALOG_FILES GSETTINGS_SCHEMA_DIR

# herdr uses its launch cwd as the default working directory for new terminals
# (exported as HERDR_STARTUP_CWD).
cd "$HOME"

exec "$HERDR_BIN" "$@"
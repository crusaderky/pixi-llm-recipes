#!/bin/bash
# Run Pi with full access to the whole host (development/debugging only).
# No GitHub policy applies: absolute paths, cmd.exe on Windows and raw HTTP all
# bypass PATH/env guards. `--no-git` is refused rather than silently ignored.
set -o errexit
set -o nounset

if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]]; then
  # MSYS bash would otherwise default an unset HOME to <prefix>/Library/home/<user>.
  export HOME="$USERPROFILE"
fi

mkdir -p ~/.pi/agent
rm -rf ~/.pi/agent/{bin,extensions,npm,skills,AGENTS.md,keybindings.json}
rm -f ~/.pi/web-search.json

if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]]; then
  # git-bash can't create symlinks; copy instead, with backslash separators.
  _WIN_PREFIX="${CONDA_PREFIX//\//\\}"
  _WIN_SRC="${_WIN_PREFIX}/home/.pi/agent"
  for _item in bin extensions npm skills AGENTS.md keybindings.json; do
    if [ -e "${_WIN_SRC}/${_item}" ]; then
      cp -r "${_WIN_SRC}/${_item}" ~/.pi/agent/
    fi
  done
  cp "${_WIN_PREFIX}/home/.pi/web-search.json" ~/.pi/
else
  ln -fs "$CONDA_PREFIX"/home/.pi/agent/{bin,extensions,npm,skills,AGENTS.md,keybindings.json} ~/.pi/agent/
  ln -fs "$CONDA_PREFIX"/home/.pi/web-search.json ~/.pi/
fi

function cleanup {
  # rsync is not packaged for Windows, so skip there rather than spam
  # "command not found".
  if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]] && command -v rsync >/dev/null 2>&1; then
    for _item in bin extensions skills AGENTS.md keybindings.json; do
      if [ -e ~/.pi/agent/"$_item" ]; then
        rsync -avcO --no-perms --no-times ~/.pi/agent/"$_item" pixi-recipes/pi-home/
      fi
    done
  fi
  rm -rf ~/.pi/agent/{bin,extensions,npm,skills,AGENTS.md,keybindings.json} ~/.pi/web-search.json
}
trap cleanup EXIT

bash "$(dirname "$0")/inject-pi-extensions.sh"
bash "$(dirname "$0")/strata/inject-model.sh"
bash "$(dirname "$0")/maya/inject-model.sh"

# Resolve the real pi binary before prepending ~/.local/bin to PATH, otherwise
# the bare `pi` below would resolve to that wrapper and re-enter.
PI_BIN="$(command -v pi)"

# Children resolve the naked pi wrapper from ~/.local/bin; $CONDA_PREFIX/bin
# stays on PATH for tools with no wrapper (stripping it breaks the rtk
# extension: "rtk binary not found").
if [ -d "$HOME/.local/bin" ]; then
  PATH="$HOME/.local/bin:$PATH"
fi
while IFS= read -r var; do
  unset "$var"
done < <(env | grep -oE '^(PIXI_|CONDA_)[^=]+')
unset INIT_CWD XML_CATALOG_FILES GSETTINGS_SCHEMA_DIR

if [ "${1:-}" = "-" ]; then
  echo "Running in empty temporary directory"
  echo "Use \`pixi run pi <directory>\` to move to a specific directory."
  DIR=$(mktemp -d)
  # Single quotes: $DIR must survive to trap time and stay quoted there, or a
  # $TMPDIR with a space would word-split into an rm -rf of pieces.
  trap 'cleanup && rm -rf "$DIR"' EXIT
else
  DIR="$1"
fi


# _FWD_ARGS avoids pixi shell-parser mangling of single-quote characters.
FWD_ARGS=()
if [ -n "${_FWD_ARGS:-}" ]; then
  while IFS= read -r -d '' arg; do
    FWD_ARGS+=("$arg")
  done < <(printf '%s' "$_FWD_ARGS" | base64 -d)
  unset _FWD_ARGS
elif [ $# -ge 2 ]; then
  FWD_ARGS=("${@:2}")
fi

# Refused rather than swallowed: no PATH/env guard can hold with full host
# access, and starting an unrestricted session after the caller asked for a
# block is worse than not starting at all.
PI_ARGS=()
for arg in "${FWD_ARGS[@]}"; do
  if [ "$arg" = "--no-git" ]; then
    echo "pi-unsafe: --no-git cannot be honoured without the sandbox." >&2
    echo "This mode has full host access and the host's GitHub credentials;" >&2
    echo "use the sandboxed \`pi --no-git\` instead." >&2
    exit 2
  fi
  PI_ARGS+=("$arg")
done
cd "$DIR"
"$PI_BIN" "${PI_ARGS[@]}"

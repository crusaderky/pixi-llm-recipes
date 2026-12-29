#!/bin/bash
# Run Pi with read/write permissions in pwd and no access anywhere else.
# Needs an AppArmor profile at /etc/apparmor.d/bwrap (`pixi run install-apparmor`).
#
# Usage: bwrap-pi.sh <dir|-> [--no-git] [--bind <dir>] [--ro-bind <dir>] ... [-- pi-args...]
#   --bind <dir> and --ro-bind <dir> take a host path used as both source and
#   destination, so the sandbox path matches the host path.
#   Forwarded args come from _FWD_ARGS (base64, null-separated, set by
#   scripts/pi) or from $2 onward for `pixi r pi -- <args>`.
#
# GitHub access is on by default under a non-destructive policy: fetch/pull,
# fast-forward pushes and gh reads/creation work, as does editing an issue or PR
# in place and your own last comment; force-push, remote branch/ref deletion,
# deleting any post and editing releases are blocked. --no-git binds no GitHub
# credential at all — that is its enforcement; the env layers only add UX.
#
# /run is a tmpfs because AF_UNIX connect() works across read-only mounts: the
# tmpfs is what hides live ssh-agent and Docker sockets.
#
# Every mount list is a bash ARRAY expanded as "${array[@]}": paths here may
# contain spaces, and bwrap creates a word-split truncated bind instead of failing.
set -o errexit
set -o nounset

if [ $# -eq 0 ]; then
  echo "bwrap-pi.sh: need a workspace directory (or -)" >&2
  exit 2
fi

# DIR is empty for the throwaway tmpfs workspace and the resolved real path otherwise.
DIR=""
WS_ARGS=()
if [ "$1" = "-" ]; then
  echo "Running in empty temporary directory"
  echo "Use \`pixi run pi <directory>\` to move to a specific directory."
  WS_ARGS=(--tmpfs /tmp/pi --chdir /tmp/pi)
else
  # -e: plain realpath canonicalises a nonexistent path and exits 0.
  DIR="$(realpath -e "$1" 2>/dev/null)" || {
    echo "bwrap-pi.sh: no such workspace directory: $1" >&2
    exit 2
  }
  WS_ARGS=(--bind "$DIR" "$DIR" --chdir "$DIR")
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

EXTRA_BINDS=()
EXTRA_RO_BINDS=()
NO_GIT=false
PI_ARGS=()
i=0
while [ $i -lt ${#FWD_ARGS[@]} ]; do
  arg="${FWD_ARGS[$i]}"
  if [ "$arg" = "--bind" ] || [ "$arg" = "--ro-bind" ]; then
    if [ $((i + 1)) -ge ${#FWD_ARGS[@]} ]; then
      echo "bwrap-pi.sh: $arg needs a directory" >&2
      exit 2
    fi
    # -e: plain realpath canonicalises a nonexistent path and exits 0.
    ABS_BIND="$(realpath -e "${FWD_ARGS[$((i + 1))]}" 2>/dev/null)" || {
      echo "bwrap-pi.sh: $arg: no such path: ${FWD_ARGS[$((i + 1))]}" >&2
      exit 2
    }
    if [ "$arg" = "--ro-bind" ]; then
      EXTRA_RO_BINDS+=(--ro-bind "$ABS_BIND" "$ABS_BIND")
      # The workspace bind wins inside itself, so a read-only request for the
      # workspace or anything inside it comes out read-write.
      if [ -n "${DIR:-}" ]; then
        case "$ABS_BIND/" in
          "$DIR"/*)
            echo "WARNING: --ro-bind $ABS_BIND is the workspace or inside it; the workspace bind" >&2
            echo "makes it read-write again. --ro-bind is for paths outside the workspace." >&2
            ;;
        esac
      fi
    else
      EXTRA_BINDS+=(--bind "$ABS_BIND" "$ABS_BIND")
    fi
    i=$((i + 2))
  elif [ "$arg" = "--no-git" ]; then
    NO_GIT=true
    i=$((i + 1))
  else
    PI_ARGS+=("$arg")
    i=$((i + 1))
  fi
done

# GitHub credentials: read-only, https-only. No ~/.ssh, ~/.git-credentials or
# ssh-agent socket — an ssh key is an unscopeable full-write credential — so
# pushes go through the `gh auth git-credential` helper. --no-git drops all of it.
GIT_BINDS=()
if [ "$NO_GIT" = false ]; then
  for p in "$HOME/.config/git" "$HOME/.config/gh"; do
    [ -e "$p" ] && GIT_BINDS+=(--ro-bind "$p" "$p")
  done
  [ -f "$HOME/.gitconfig" ] && GIT_BINDS+=(--ro-bind "$HOME/.gitconfig" "$HOME/.gitconfig")
  # A keyring-stored token (gh auth login --secure-storage) is invisible here:
  # the /run tmpfs takes the keyring's D-Bus socket with it, and pushes fail
  # with "could not read Username". `pixi r install-git` migrates it.
  if [ -f "$HOME/.config/gh/hosts.yml" ] \
     && grep -q 'user:' "$HOME/.config/gh/hosts.yml" \
     && ! grep -q 'oauth_token' "$HOME/.config/gh/hosts.yml"; then
    echo "WARNING: gh token is in the system keyring, which this sandbox cannot" >&2
    echo "read (/run is hidden) — pushes inside the session will fail. Run" >&2
    echo "'pixi r install-git' on the host: it re-stores the token in plain" >&2
    echo "hosts.yml storage."
  fi
fi

# GitHub policy layer (scripts/git-guards: git/gh PATH wrappers plus the hooks/
# symlink farm over hook-dispatch). Present in every mode; no flag re-enables
# destructive activity. $GUARD_BIN is bound read-only after the workdir bind, so
# it stays read-only even when the workspace is this repo.
GUARD_BIN="$(cd "$(dirname "$0")/git-guards" && pwd)"
HOOKS_DIR="$GUARD_BIN/hooks"
# /etc/resolv.conf is a symlink into /run/systemd/resolve on systemd hosts, so
# the /run tmpfs would break name resolution. Resolver sockets carry no privilege.
RESOLV_BIND=()
[ -d /run/systemd/resolve ] && RESOLV_BIND=(--ro-bind /run/systemd/resolve /run/systemd/resolve)

POLICY_ARGS=(--setenv PATH "$GUARD_BIN:$PATH")
if [ "$NO_GIT" = true ]; then
  POLICY_ARGS+=(--setenv PI_GIT_GUARD blocked)
  POLICY_ARGS+=(--setenv GIT_ALLOW_PROTOCOL file)
  POLICY_ARGS+=(--setenv GIT_TERMINAL_PROMPT 0)
  POLICY_ARGS+=(--setenv GH_CONFIG_DIR /tmp/pi-gh-empty)
  # No credential carrier may survive: environment tokens, ssh/askpass hooks and
  # GIT_CONFIG_* (a host shell can carry an http.<url>.extraheader Authorization).
  POLICY_ARGS+=(--unsetenv SSH_AUTH_SOCK)
  POLICY_ARGS+=(--unsetenv GH_TOKEN --unsetenv GITHUB_TOKEN)
  POLICY_ARGS+=(--unsetenv GH_ENTERPRISE_TOKEN --unsetenv GITHUB_ENTERPRISE_TOKEN)
  POLICY_ARGS+=(--unsetenv GIT_CONFIG_COUNT --unsetenv GIT_CONFIG_KEY_0 --unsetenv GIT_CONFIG_VALUE_0)
  POLICY_ARGS+=(--unsetenv GIT_ASKPASS --unsetenv SSH_ASKPASS --unsetenv GIT_SSH_COMMAND)
else
  POLICY_ARGS+=(--setenv PI_GIT_GUARD restricted)
  # core.hooksPath for this session only, like a -c flag. hook-dispatch carries
  # the pre-push policy and delegates every other hook name to the repository's
  # own hooks. The git wrapper re-injects these on every invocation.
  POLICY_ARGS+=(--setenv GIT_CONFIG_COUNT 1)
  POLICY_ARGS+=(--setenv GIT_CONFIG_KEY_0 core.hooksPath)
  POLICY_ARGS+=(--setenv GIT_CONFIG_VALUE_0 "$HOOKS_DIR")
fi

# --dev /dev starts a fresh /dev, so every /dev/nvidia* node must be dev-bound
# through. /dev/nvidia-uvm is created on demand by the setuid nvidia-modprobe
# helper; without it CUDA initialisation fails even with the other nodes present.
CUDA_BINDS=()
if [ -e /dev/nvidiactl ]; then
  command -v nvidia-modprobe > /dev/null 2>&1 && nvidia-modprobe -u -c=0 || true
  for d in /dev/nvidia*; do
    [ -c "$d" ] || [ -b "$d" ] || continue
    CUDA_BINDS+=(--dev-bind "$d" "$d")
  done
  # Driver metadata for nvidia-smi's version line.
  [ -d /proc/driver/nvidia ] && CUDA_BINDS+=(--ro-bind /proc/driver/nvidia /proc/driver/nvidia)
fi

# AMD ROCm needs the same treatment: --dev /dev hides /dev/dri and /dev/kfd.
# Bind only existing device nodes; GPU-less hosts and CI remain unchanged.
AMD_BINDS=()
for d in /dev/dri/* /dev/kfd; do
  [ -c "$d" ] || [ -b "$d" ] || continue
  AMD_BINDS+=(--dev-bind "$d" "$d")
done

_PIXI_ROOT="$(dirname "$(dirname "$PIXI_EXE")")"  # Typically ~/.pixi
_CONDA_PREFIX="$CONDA_PREFIX"

# A git worktree needs the main repository's .git read-write to read shared
# objects and update worktree admin files.
WORKTREE_BINDS=()
HERDR_WORKTREE_BINDS=()
HERDR_WT_ENV=()
if [ -n "$DIR" ]; then
  if GD="$(git -C "$DIR" rev-parse --git-dir 2>/dev/null)" \
     && GC="$(git -C "$DIR" rev-parse --git-common-dir 2>/dev/null)"; then
    GD_ABS="$(cd "$DIR" && cd "$GD" && pwd)"
    GC_ABS="$(cd "$DIR" && cd "$GC" && pwd)"
    if [ "$GD_ABS" != "$GC_ABS" ]; then
      WORKTREE_BINDS=(--bind "$GC_ABS" "$GC_ABS")
    fi
  fi

  # Bind the project-specific Herdr worktree root only when DIR is a Git
  # checkout root — including when DIR is itself a worktree, since the
  # current-worktree bind does not expose persistent siblings.
  if GIT_ROOT="$(git -C "$DIR" rev-parse --show-toplevel 2>/dev/null)" \
     && [ "$GIT_ROOT" = "$DIR" ]; then
    HERDR_WORKTREES="$HOME/.herdr/worktrees"
    case "$DIR" in
      "$HERDR_WORKTREES"/*/*)
        HERDR_PROJECT="${DIR#"$HERDR_WORKTREES"/}"
        HERDR_PROJECT="${HERDR_PROJECT%%/*}"
        ;;
      *)
        HERDR_PROJECT="$(basename "$DIR")"
        ;;
    esac
    HERDR_WORKTREE_DIR="$HERDR_WORKTREES/$HERDR_PROJECT"
    mkdir -p "$HERDR_WORKTREE_DIR"
    HERDR_WORKTREE_BINDS=(--bind "$HERDR_WORKTREE_DIR" "$HERDR_WORKTREE_DIR")
    # pi-subagents' `worktree: true` defaults to {dirname(repoRoot)}/worktrees,
    # which no bind reaches. It appends basename(repoRoot) itself, so the leaf
    # lands under $HERDR_WORKTREE_DIR. Set only alongside that bind: an unbound
    # root would be created in the /home tmpfs and lost with the sandbox. From
    # inside a worktree the built path is the checkout itself, which pi-subagents
    # rejects as unsafe.
    HERDR_WT_ENV=(--setenv PI_SUBAGENTS_WORKTREE_DIR "$HERDR_WORKTREES")
  fi
fi

mkdir -p ~/.cache/ccache
mkdir -p ~/.cache/llamacpp-changelog
mkdir -p ~/.cache/pip
mkdir -p ~/.cache/pre-commit
mkdir -p ~/.cache/rattler
mkdir -p ~/.cache/uv
mkdir -p ~/.pi/agent/sessions
mkdir -p ~/.config/rtk

for f in auth trust settings mcp mcp-auth; do
  if [ ! -f ~/.pi/agent/$f.json ]; then
    echo "{}" > ~/.pi/agent/$f.json
  fi
done
if [ ! -f ~/.pi/agent/caveman.json ]; then
  echo '{"defaultLevel": "lite", "showStatus": true}' > ~/.pi/agent/caveman.json
fi
if [ ! -f ~/.pi/agent/models.json ]; then
  echo '{"providers": {}}' > ~/.pi/agent/models.json
fi

bash "$(dirname "$0")/inject-pi-extensions.sh"
bash "$(dirname "$0")/strata/inject-model.sh"
bash "$(dirname "$0")/maya/inject-model.sh"

function cleanup {
  rsync -avcO --no-perms --no-times "$_CONDA_PREFIX"/home/.pi/agent/{skills,AGENTS.md,keybindings.json} pixi-recipes/pi-home/
}
trap cleanup EXIT

# Unset all PIXI_*/CONDA_* and the pixi-activation env vars.
while IFS= read -r var; do
  unset "$var"
done < <(env | grep -oE '^(PIXI_|CONDA_)[^=]+')
unset INIT_CWD XML_CATALOG_FILES GSETTINGS_SCHEMA_DIR

# Herdr's control channel is host-only: its socket lives under ~/.config/herdr
# and /home is a tmpfs here, so an inherited HERDR_SOCKET_PATH points at nothing.
# Dropping the variables makes `machine: "local"` fail as "not in Herdr" before
# it tries to open a tab. Never bind the socket: `pane send-keys`/`pane read`
# would be arbitrary control of every host pane.
unset HERDR_ENV HERDR_PANE_ID HERDR_WORKSPACE_ID HERDR_TAB_ID \
      HERDR_SOCKET_PATH HERDR_CLIENT_SOCKET_PATH

# No display is reachable here (/run and /tmp are tmpfs), yet an inherited
# WAYLAND_DISPLAY/DISPLAY would make Pi spawn wl-copy/xclip/xsel and report
# "Clipboard unavailable" instead of emitting OSC 52. PI_CLIPBOARD_OSC52 pins the
# fallback; herdr's host-side client turns the escape sequence into a real
# clipboard write.
unset WAYLAND_DISPLAY DISPLAY
export PI_CLIPBOARD_OSC52=1

# ~/.pi/agent/intercom is a fresh tmpfs per sandbox, so the pi-intercom broker
# and its socket are private: sessions in one sandbox can message each other,
# host instances and other sandboxes cannot.
#
# Mount order. The workspace bind is applied last, so it stays writable even
# when a --ro-bind path is its ancestor; read-only requests inside the workspace
# are shadowed. Binding an ancestor of something already bound detaches that
# earlier mount, so bind the directory wanted, never the parent of $HOME or
# $CONDA_PREFIX. --ro-bind $_CONDA_PREFIX and $GUARD_BIN come after
# "${WS_ARGS[@]}" so they stay read-only even when the workspace is this repo.

bwrap \
  --ro-bind / / \
  --dev /dev \
  --proc /proc \
  --tmpfs /tmp \
  --tmpfs /home \
  --tmpfs /root \
  --tmpfs /run \
  "${RESOLV_BIND[@]}" \
  --bind "$HOME/.cache/ccache"            "$HOME/.cache/ccache" \
  --bind "$HOME/.cache/llamacpp-changelog"    "$HOME/.cache/llamacpp-changelog" \
  --bind "$HOME/.cache/pip"               "$HOME/.cache/pip" \
  --bind "$HOME/.cache/pre-commit"        "$HOME/.cache/pre-commit" \
  --bind "$HOME/.cache/rattler"           "$HOME/.cache/rattler" \
  --bind "$HOME/.cache/uv"                "$HOME/.cache/uv" \
  --bind "$HOME/.config/rtk"              "$HOME/.config/rtk" \
  --bind "$_CONDA_PREFIX/home/.pi"        "$HOME/.pi" \
  --bind "$HOME/.pi/agent/auth.json"      "$HOME/.pi/agent/auth.json" \
  --bind "$HOME/.pi/agent/trust.json"     "$HOME/.pi/agent/trust.json" \
  --bind "$HOME/.pi/agent/settings.json"  "$HOME/.pi/agent/settings.json" \
  --bind "$HOME/.pi/agent/models.json"    "$HOME/.pi/agent/models.json" \
  --bind "$HOME/.pi/agent/caveman.json"   "$HOME/.pi/agent/caveman.json" \
  --bind "$HOME/.pi/agent/mcp.json"       "$HOME/.pi/agent/mcp.json" \
  --bind "$HOME/.pi/agent/mcp-auth.json"  "$HOME/.pi/agent/mcp-auth.json" \
  --bind "$HOME/.pi/agent/sessions"       "$HOME/.pi/agent/sessions" \
  --tmpfs "$HOME/.pi/agent/intercom" \
  --ro-bind "$_PIXI_ROOT"                 "$_PIXI_ROOT" \
  "${EXTRA_BINDS[@]}" \
  "${EXTRA_RO_BINDS[@]}" \
  "${HERDR_WORKTREE_BINDS[@]}" \
  "${HERDR_WT_ENV[@]}" \
  "${WORKTREE_BINDS[@]}" \
  "${GIT_BINDS[@]}" \
  "${CUDA_BINDS[@]}" \
  "${AMD_BINDS[@]}" \
  "${POLICY_ARGS[@]}" \
  "${WS_ARGS[@]}" \
  --ro-bind "$GUARD_BIN"                  "$GUARD_BIN" \
  --ro-bind "$_CONDA_PREFIX"              "$_CONDA_PREFIX" \
  --die-with-parent \
  --unshare-all --share-net \
  -- pi "${PI_ARGS[@]}"

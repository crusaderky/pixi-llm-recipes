#!/bin/bash
# Run Pi with read/write permissions in pwd and no access anywhere else
# Needs an AppArmor profile at /etc/apparmor.d/bwrap; install it with
# `pixi run install-apparmor` (see scripts/install-apparmor.sh).
#
# NVIDIA GPUs are passed through when the host has the driver loaded
# (/dev/nvidia* are dev-bound through the fresh --dev /dev), so CUDA builds
# and llama.cpp GPU runs work from inside the sandbox.
#
# Usage: bwrap-pi.sh <dir|-> [--no-git] [--bind <dir>] [--ro-bind <dir>] ... [-- pi-args...]
#   --bind <dir>    exposes the directory read-write; --ro-bind <dir> the same
#   directory read-only. Both take a host path and are applied as both the
#   source and the destination, so the sandbox path matches the host path.
#   Git/GitHub access is ON by default under a non-destructive policy: fetch/pull,
#   fast-forward pushes and gh reads/creation work, as does editing an issue or PR
#   in place (gh issue edit / gh pr edit) and your own last comment
#   (gh issue/pr comment --edit-last); force-push, remote branch/ref
#   deletion, deleting any post and editing releases are blocked.
#   --no-git binds no GitHub credential at all — that is its enforcement — and
#   switches git's network transport and gh off as a UX layer.
#   GitHub authentication is https + the gh token only: ssh keys/sockets are
#   never bound in (an agent/key is an unscopeable full-write credential), and
#   the host's /run is hidden behind a tmpfs (it holds live ssh-agent sockets
#   and the docker sockets — root-equivalent escapes; AF_UNIX connect() works
#   across read-only mounts, so hiding them requires the tmpfs). Only
#   /run/systemd/resolve is re-exposed afterwards: /etc/resolv.conf is a symlink
#   into it on systemd hosts, and its sockets carry no privilege.
#   Forwarded args are read from _FWD_ARGS env var (base64-encoded, null-separated,
#   set by the scripts/pi wrapper) or, as a fallback, from positional args $2 onward
#   (for direct `pixi r pi -- <args>` invocations).
#   Herdr's control channel is host-only (its socket is under ~/.config/herdr, and
#   /home is a tmpfs here), so the HERDR_* control variables are unset and
#   pi-subagents' `machine: "local"` fails before it can try to open a tab.
#   There is no display either (/run and /tmp are tmpfs, so the compositor's
#   socket is unreachable), so WAYLAND_DISPLAY/DISPLAY are dropped and Pi is
#   pointed at OSC 52: herdr's client runs on the host and writes the real
#   clipboard from that escape sequence.
#   Managed worktrees (PI_SUBAGENTS_WORKTREE_DIR) are pointed at the per-project
#   ~/.herdr/worktrees dir bound here — the same place the git-worktree skill uses.
#   Every path here may contain spaces (the workspace, $HOME, the conda prefix,
#   the pixi root, the herdr worktree dir), so each mount list is a bash ARRAY
#   expanded as "${array[@]}". A space-joined string would word-split into a
#   truncated bind, and bwrap creates the truncated path instead of failing.
set -o errexit
set -o nounset

if [ $# -eq 0 ]; then
  echo "bwrap-pi.sh: need a workspace directory (or -)" >&2
  exit 2
fi

# DIR stays empty for the throwaway tmpfs workspace and is the resolved real
# directory otherwise, so every "is this a real workspace?" test below checks it
# rather than re-reading $1.
DIR=""
WS_ARGS=()
if [ "$1" = "-" ]; then
  echo "Running in empty temporary directory"
  echo "Use \`pixi run pi <directory>\` to move to a specific directory."
  WS_ARGS=(--tmpfs /tmp/pi --chdir /tmp/pi)
else
  # -e: refuse a typo here, naming the workspace, rather than letting bwrap fail
  # later on a source path the caller cannot tell apart from one of its binds.
  DIR="$(realpath -e "$1" 2>/dev/null)" || {
    echo "bwrap-pi.sh: no such workspace directory: $1" >&2
    exit 2
  }
  WS_ARGS=(--bind "$DIR" "$DIR" --chdir "$DIR")
fi


# Decode forwarded args from env var (base64 encoded, null-separated).
# Avoids pixi shell-parser mangling of single-quote characters.
# Falls back to positional args ($2 onward) when _FWD_ARGS is not set,
# for direct `pixi r pi -- <args>` invocations that bypass scripts/pi.
FWD_ARGS=()
if [ -n "${_FWD_ARGS:-}" ]; then
  while IFS= read -r -d '' arg; do
    FWD_ARGS+=("$arg")
  done < <(printf '%s' "$_FWD_ARGS" | base64 -d)
  unset _FWD_ARGS
elif [ $# -ge 2 ]; then
  FWD_ARGS=("${@:2}")
fi

# Parse --bind / --ro-bind <dir> pairs and --no-git flags from forwarded args.
# Accumulated as arrays, not strings, so a bound path may contain spaces.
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
    # -e is what makes this a check: plain realpath canonicalises a path that
    # does not exist and exits 0, so a mistyped --bind target used to reach
    # bwrap and fail there with an unnamed "source path" error.
    ABS_BIND="$(realpath -e "${FWD_ARGS[$((i + 1))]}" 2>/dev/null)" || {
      echo "bwrap-pi.sh: $arg: no such path: ${FWD_ARGS[$((i + 1))]}" >&2
      exit 2
    }
    if [ "$arg" = "--ro-bind" ]; then
      EXTRA_RO_BINDS+=(--ro-bind "$ABS_BIND" "$ABS_BIND")
      # The workspace bind is applied after these and wins inside itself, so a
      # read-only request pointing at the workspace or something inside it comes
      # out read-write. Warn rather than let that pass silently.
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

# Git/GitHub credentials: bound read-only, and https-only. ~/.gitconfig and
# ~/.config/git carry identity and behaviour; ~/.config/gh carries the gh
# token (read-only — gh does not need to write it: run `gh auth refresh` from
# your own shell when it expires, and it also keeps the agent from adding gh
# aliases, which the policy wrapper cannot see through). Nothing else: no
# ~/.ssh, no ~/.git-credentials, no ssh-agent socket — ssh keys are unscopeable
# full-write credentials, so the sandbox pushes over https through the
# `gh auth git-credential` helper instead. --no-git drops all of it.
GIT_BINDS=()
if [ "$NO_GIT" = false ]; then
  for p in "$HOME/.config/git" "$HOME/.config/gh"; do
    [ -e "$p" ] && GIT_BINDS+=(--ro-bind "$p" "$p")
  done
  [ -f "$HOME/.gitconfig" ] && GIT_BINDS+=(--ro-bind "$HOME/.gitconfig" "$HOME/.gitconfig")
  # The gh token must be in plain hosts.yml storage: a keyring-stored one
  # (gh auth login --secure-storage) is invisible here, because the /run
  # tmpfs below takes the keyring's D-Bus socket with it, and every push
  # inside the session fails with "could not read Username". Warn now
  # instead of failing later; `pixi r install-git` migrates the token.
  if [ -f "$HOME/.config/gh/hosts.yml" ] \
     && grep -q 'user:' "$HOME/.config/gh/hosts.yml" \
     && ! grep -q 'oauth_token' "$HOME/.config/gh/hosts.yml"; then
    echo "WARNING: gh token is in the system keyring, which this sandbox cannot" >&2
    echo "read (/run is hidden) — pushes inside the session will fail. Run" >&2
    echo "'pixi r install-git' on the host: it re-stores the token in plain" >&2
    echo "hosts.yml storage."
  fi
fi

# GitHub policy layer (scripts/git-guards: the git/gh PATH wrappers plus the
# hooks/ symlink farm over hook-dispatch). Present in every mode; there is no
# flag that re-enables destructive activity.
#   default:   non-destructive policy — git/gh work, but force-push, remote
#              ref/branch deletion, deleting any post and editing releases are
#              blocked (guard wrappers on PATH + the pre-push policy hook).
#   --no-git:  no GitHub credential is bound (above) — that is the enforcement:
#              without a token or key there is nothing to write with. The env
#              layers below only add UX (git's network transport off, gh pointed
#              at an empty config); they are not load-bearing.
# $GUARD_BIN is bound read-only at the bottom of the bwrap invocation — after
# the workdir bind, so it stays read-only even when the workspace is this repo.
GUARD_BIN="$(cd "$(dirname "$0")/git-guards" && pwd)"
HOOKS_DIR="$GUARD_BIN/hooks"
# DNS: /etc/resolv.conf is a symlink into /run/systemd/resolve on systemd
# hosts, so the /run tmpfs below would break name resolution. Re-expose that
# one directory (resolver sockets only, no privilege).
RESOLV_BIND=()
[ -d /run/systemd/resolve ] && RESOLV_BIND=(--ro-bind /run/systemd/resolve /run/systemd/resolve)

POLICY_ARGS=(--setenv PATH "$GUARD_BIN:$PATH")
if [ "$NO_GIT" = true ]; then
  POLICY_ARGS+=(--setenv PI_GIT_GUARD blocked)
  POLICY_ARGS+=(--setenv GIT_ALLOW_PROTOCOL file)
  POLICY_ARGS+=(--setenv GIT_TERMINAL_PROMPT 0)
  POLICY_ARGS+=(--setenv GH_CONFIG_DIR /tmp/pi-gh-empty)
  # No credential carrier may survive into this mode: environment tokens, the
  # ssh/askpass hooks, and GIT_CONFIG_* (a host shell can carry an
  # http.<url>.extraheader Authorization there).
  POLICY_ARGS+=(--unsetenv SSH_AUTH_SOCK)
  POLICY_ARGS+=(--unsetenv GH_TOKEN --unsetenv GITHUB_TOKEN)
  POLICY_ARGS+=(--unsetenv GH_ENTERPRISE_TOKEN --unsetenv GITHUB_ENTERPRISE_TOKEN)
  POLICY_ARGS+=(--unsetenv GIT_CONFIG_COUNT --unsetenv GIT_CONFIG_KEY_0 --unsetenv GIT_CONFIG_VALUE_0)
  POLICY_ARGS+=(--unsetenv GIT_ASKPASS --unsetenv SSH_ASKPASS --unsetenv GIT_SSH_COMMAND)
else
  POLICY_ARGS+=(--setenv PI_GIT_GUARD restricted)
  # core.hooksPath for this session only (like a -c flag): the host's own git
  # config is never touched. hook-dispatch carries the pre-push policy and
  # delegates every other hook name to the repository's own hooks. The git
  # wrapper re-injects these on every invocation, so the agent cannot drop them
  # by rewriting its environment.
  POLICY_ARGS+=(--setenv GIT_CONFIG_COUNT 1)
  POLICY_ARGS+=(--setenv GIT_CONFIG_KEY_0 core.hooksPath)
  POLICY_ARGS+=(--setenv GIT_CONFIG_VALUE_0 "$HOOKS_DIR")
fi

# Expose NVIDIA CUDA devices when the host driver is loaded. --dev /dev
# starts a fresh /dev, so every /dev/nvidia* node must be dev-bound through.
# /dev/nvidia-uvm is created on demand by the setuid nvidia-modprobe helper;
# without it CUDA initialisation fails even with the other nodes present.
# No-op on hosts without an NVIDIA driver.
CUDA_BINDS=()
if [ -e /dev/nvidiactl ]; then
  command -v nvidia-modprobe > /dev/null 2>&1 && nvidia-modprobe -u -c=0 || true
  for d in /dev/nvidia*; do
    [ -c "$d" ] || [ -b "$d" ] || continue
    CUDA_BINDS+=(--dev-bind "$d" "$d")
  done
  # Driver metadata, used by nvidia-smi for its version line; harmless if absent.
  [ -d /proc/driver/nvidia ] && CUDA_BINDS+=(--ro-bind /proc/driver/nvidia /proc/driver/nvidia)
fi

_PIXI_ROOT="$(dirname "$(dirname "$PIXI_EXE")")"  # Typically ~/.pixi
_CONDA_PREFIX="$CONDA_PREFIX"

# If the working directory is a git worktree, bind the main repository's .git
# directory read-write so git can read shared objects and update worktree admin
# files (refs, locks) without exposing the main worktree's checked-out files.
WORKTREE_BINDS=()
HERDR_WORKTREE_BINDS=()
# --setenv args for pi-subagents' managed worktrees (see the Herdr worktree
# branch below); empty unless that branch binds a host-visible worktree root.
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

  # Herdr worktrees must survive this sandbox. Only expose the project-specific
  # worktree directory when DIR is the root of an actual Git checkout. Keep this
  # bind when DIR is already a worktree too: the current-worktree bind alone
  # would not expose persistent siblings. Derive the project name from its path
  # instead of treating the worktree name as a new project; the target path is
  # unchanged.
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
    # pi-subagents' managed worktrees (`worktree: true`) default to
    # {dirname(repoRoot)}/worktrees, which no bind reaches, so `git worktree add`
    # fails there. Point them at the bound per-project dir: it appends
    # basename(repoRoot) itself, so the leaf lands under $HERDR_WORKTREE_DIR and is
    # host-visible and durable. Only set when that bind exists — an unbound root
    # would be created in the /home tmpfs and silently lost with the sandbox. From
    # inside a worktree the built path is the checkout itself, which pi-subagents
    # rejects as unsafe; create siblings by hand as the git-worktree skill says.
    HERDR_WT_ENV=(--setenv PI_SUBAGENTS_WORKTREE_DIR "$HERDR_WORKTREES")
  fi
fi

mkdir -p ~/.cache/ccache
mkdir -p ~/.cache/llama-cpp-changelog
mkdir -p ~/.cache/pip
mkdir -p ~/.cache/pre-commit
mkdir -p ~/.cache/rattler
mkdir -p ~/.cache/uv
mkdir -p ~/.pi/agent/sessions
mkdir -p ~/.config/rtk

for f in auth trust settings; do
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

# Unset all PIXI_*/CONDA_* and the pixi-activation env vars
while IFS= read -r var; do
  unset "$var"
done < <(env | grep -oE '^(PIXI_|CONDA_)[^=]+')
unset INIT_CWD XML_CATALOG_FILES GSETTINGS_SCHEMA_DIR

# Herdr's control channel is host-only: its socket lives under ~/.config/herdr (or a
# named session's folder) and /home is a tmpfs here, so an inherited
# HERDR_SOCKET_PATH points at nothing. Dropping the control variables makes
# pi-subagents' `machine: "local"` fail as "not in Herdr" before it tries to open
# a tab — the honest cause — instead of reporting the (running) server as stopped,
# and keeps the herdr skill's HERDR_ENV=1 precondition from claiming a control
# channel this sandbox does not have. The socket must never be bound: `pane
# send-keys`/`pane read` would be arbitrary control of every host pane.
unset HERDR_ENV HERDR_PANE_ID HERDR_WORKSPACE_ID HERDR_TAB_ID \
      HERDR_SOCKET_PATH HERDR_CLIENT_SOCKET_PATH

# Clipboard: no display is reachable here (/run and /tmp are tmpfs), yet an
# inherited WAYLAND_DISPLAY/DISPLAY would make Pi believe otherwise. It would
# then spawn wl-copy/xclip/xsel — all of which fail to connect — and report
# "Clipboard unavailable" instead of falling back to OSC 52, which it only emits
# for headless or remote sessions. Dropping the display variables makes the
# sandbox honestly headless, and PI_CLIPBOARD_OSC52 pins the fallback even if a
# future Pi changes that heuristic. Herdr's client (host side) captures the OSC
# 52 write and puts it on the real clipboard; a plain terminal would do the same
# or ignore it, never worse than the failure.
unset WAYLAND_DISPLAY DISPLAY
export PI_CLIPBOARD_OSC52=1

# pi-intercom setup note:
# ~/.pi/agent/intercom is a fresh tmpfs per sandbox: the pi-intercom broker, its unix
# socket, and all of its runtime state stay private to this sandbox. Sessions inside the
# same sandbox (pi and all its pi-subagents children) can message each other;
# independent sandboxes or unsandboxed pi instances on the host cannot be reached.
# Parallel sandboxes don't conflict: each has its own broker on its own private socket.
# Note: --ro-bind $_CONDA_PREFIX must be after the workspace bind.
# The caller's read-only binds ($EXTRA_RO_BINDS) go BEFORE "${WS_ARGS[@]}", like
# --bind does: the workspace bind is applied last, so it stays writable even
# when a --ro-bind path is its ancestor — `--ro-bind ..` exposes sibling
# directories read-only while the project stays writable. Read-only requests
# inside the workspace are therefore shadowed (warned about above).
# The flip side, for both flags: binding an ancestor of something the sandbox
# already binds detaches that earlier mount, so bind the directory you want,
# never the parent of $HOME or of $CONDA_PREFIX.
# When setting pixi-llm-recipes as the project root for the bind,
# re-bind $CONDA_PREFIX as read-only after it's bound as read-write.
# Same for $GUARD_BIN: after "${WS_ARGS[@]}", so the policy files stay read-only
# even when the workspace is this repo (which would bind them read-write).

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
  --bind "$HOME/.cache/llama-cpp-changelog"    "$HOME/.cache/llama-cpp-changelog" \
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
  "${POLICY_ARGS[@]}" \
  "${WS_ARGS[@]}" \
  --ro-bind "$GUARD_BIN"                  "$GUARD_BIN" \
  --ro-bind "$_CONDA_PREFIX"              "$_CONDA_PREFIX" \
  --die-with-parent \
  --unshare-all --share-net \
  -- pi "${PI_ARGS[@]}"

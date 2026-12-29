#!/bin/bash
# Run OpenDesign's daemon — and every agent and shell it spawns — in one
# bubblewrap namespace, with read/write access to the workspace and to the one
# shared state root at ~/.od. Needs an AppArmor profile at /etc/apparmor.d/bwrap
# (`pixi run install-apparmor`).
#
# Usage: opendesign-bwrap.sh <dir|-> [--no-git] [--bind <dir>] [--ro-bind <dir>]
#                            [--port <n>] [-- od-args...]
#   --bind <dir> / --ro-bind <dir> take a host path used as both source and
#                  destination, as in bwrap-pi.sh. The workspace bind is applied
#                  last and wins inside itself; a read-only bind at or inside the
#                  workspace comes out writable and is warned about.
#   --port <n>     daemon port, default 7456. The daemon always binds
#                  127.0.0.1; there is no LAN option and --host is refused.
#   --no-git       bind no GitHub/Git credential at all, as the Pi launcher does.
#   Anything else is appended to `daemon start --serve-web --no-open`. Forwarded
#   args come from _FWD_ARGS (base64, null-separated, set by
#   scripts/install/opendesign) or from $2 onward.
set -o errexit
set -o nounset

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${CONDA_PREFIX:-}" ]; then
  echo "opendesign-bwrap.sh: run through the design pixi environment" >&2
  echo "(CONDA_PREFIX is unset; use \`pixi r opendesign <dir>\` or the wrapper)" >&2
  exit 2
fi
PREFIX="$CONDA_PREFIX"
APP="$PREFIX/opt/opendesign"
NODE="$PREFIX/bin/node"
OD_MJS="$APP/apps/daemon/bin/od.mjs"
PI_BIN="$PREFIX/bin/pi"
DEFAULT_PORT=7456

for required in "$NODE" "$OD_MJS" "$PI_BIN" "$APP/apps/web/out/index.html"; do
  if [ ! -e "$required" ]; then
    echo "opendesign-bwrap.sh: missing $required" >&2
    echo "The design environment is incomplete; run \`pixi install -e design\`." >&2
    exit 2
  fi
done

# `-` is a throwaway tmpfs workspace inside the namespace, as in bwrap-pi.sh.
WK_ARGS=()
WORKSPACE=""
if [ "${1:-}" = "-" ]; then
  echo "Running in an empty temporary directory (nothing is persisted)"
  WORKSPACE="/tmp/opendesign-workspace"
  WK_ARGS=(--tmpfs "$WORKSPACE" --chdir "$WORKSPACE")
else
  if [ -z "${1:-}" ]; then
    echo "opendesign-bwrap.sh: need a workspace directory (or -)" >&2
    exit 2
  fi
  if [ ! -d "$1" ]; then
    echo "opendesign-bwrap.sh: no such workspace directory: $1" >&2
    exit 2
  fi
  WORKSPACE="$(realpath "$1")"
  WK_ARGS=(--bind "$WORKSPACE" "$WORKSPACE" --chdir "$WORKSPACE")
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
PORT="$DEFAULT_PORT"
OD_ARGS=()
i=0
while [ $i -lt ${#FWD_ARGS[@]} ]; do
  arg="${FWD_ARGS[$i]}"
  case "$arg" in
    --bind | --ro-bind)
      if [ $((i + 1)) -ge ${#FWD_ARGS[@]} ]; then
        echo "opendesign-bwrap.sh: $arg needs a directory" >&2
        exit 2
      fi
      # -e: plain realpath canonicalises a nonexistent path and exits 0.
      ABS_BIND="$(realpath -e "${FWD_ARGS[$((i + 1))]}" 2>/dev/null)" || {
        echo "opendesign-bwrap.sh: $arg: no such path: ${FWD_ARGS[$((i + 1))]}" >&2
        exit 2
      }
      if [ "$arg" = "--ro-bind" ]; then
        EXTRA_RO_BINDS+=(--ro-bind "$ABS_BIND" "$ABS_BIND")
        # The workspace bind wins inside itself, so a read-only request for the
        # workspace or anything inside it comes out read-write.
        if [ -n "${WORKSPACE:-}" ]; then
          case "$ABS_BIND/" in
            "$WORKSPACE"/*)
              echo "WARNING: --ro-bind $ABS_BIND is the workspace or inside it; the workspace bind" >&2
              echo "makes it read-write again. --ro-bind is for paths outside the workspace." >&2
              ;;
          esac
        fi
      else
        EXTRA_BINDS+=(--bind "$ABS_BIND" "$ABS_BIND")
      fi
      i=$((i + 2))
      ;;
    --no-git)
      NO_GIT=true
      i=$((i + 1))
      ;;
    --)
      # pixi's argument separator, if this script is called directly.
      i=$((i + 1))
      ;;
    --port)
      if [ $((i + 1)) -ge ${#FWD_ARGS[@]} ]; then
        echo "opendesign-bwrap.sh: --port needs a number" >&2
        exit 2
      fi
      PORT="${FWD_ARGS[$((i + 1))]}"
      i=$((i + 2))
      ;;
    --port=*)
      PORT="${arg#--port=}"
      i=$((i + 1))
      ;;
    --host | --host=*)
      echo "opendesign-bwrap.sh: --host is not supported; the daemon always binds 127.0.0.1" >&2
      exit 2
      ;;
    *)
      OD_ARGS+=("$arg")
      i=$((i + 1))
      ;;
  esac
done
case "$PORT" in
  '' | *[!0-9]*)
    echo "opendesign-bwrap.sh: --port must be a number, got '$PORT'" >&2
    exit 2
    ;;
esac

# OpenDesign keeps all its state in one directory (resolveDataDir in
# daemon-paths.js, default <projectRoot>/.od), and none of it is per-checkout,
# so it lives in $HOME/.od: one shared set of projects, logins and settings
# instead of a fresh install per repository. /home is a tmpfs here, so the bind
# is what makes it persist. Created on the host up front so `-` still gets real
# state.
OD_STATE="$HOME/.od"
DATA_DIR="$OD_STATE"
INSTALL_DIR="$OD_STATE/installation"
AGENT_HOME="$OD_STATE/agent-home"
mkdir -p "$DATA_DIR" "$INSTALL_DIR" "$AGENT_HOME" \
  "$OD_STATE/cache" "$OD_STATE/config" "$OD_STATE/data" "$OD_STATE/state" "$OD_STATE/tmp"

# One shared state root means one daemon at a time: two writing the same
# app.sqlite corrupt it. A match may be an agent the daemon spawned rather than
# the daemon itself; either way something is already on this root.
# /proc/<pid>/environ is 0400, so the -r test is required: a failed input
# redirect is reported by the shell itself, and `2>/dev/null` after `<file` is
# too late. The group redirect covers a process exiting between test and read.
for env_file in /proc/[0-9]*/environ; do
  [ -r "$env_file" ] || continue
  if { tr '\0' '\n' <"$env_file"; } 2>/dev/null | grep -qx "OD_DATA_DIR=$OD_STATE"; then
    other_pid="${env_file#/proc/}"
    echo "WARNING: an OpenDesign session (pid ${other_pid%%/*}) is already using $OD_STATE." >&2
    echo "         A second daemon shares one SQLite database with it — stop the first." >&2
    break
  fi
done

# Drop inherited OD_*/OPEN_DESIGN* settings before applying the explicit values
# below. OD_SANDBOX_MODE stays unset: bubblewrap is the isolation, and upstream's
# mode would relocate HOME and break Pi's config, gh's config lookup and the binds.
while IFS= read -r var; do
  unset "$var"
done < <(env | grep -oE '^(OD_|OPEN_DESIGN)[^=]+')

# Same seeding bwrap-pi.sh does, so the daemon's Pi sees the Pi launcher's config.
# scripts/strata/inject-model.sh is not run: it needs Python, and the normal Pi
# launcher already keeps the Strata provider entry in models.json.
mkdir -p "$HOME/.pi/agent/sessions"
for f in auth trust settings mcp mcp-auth; do
  if [ ! -f "$HOME/.pi/agent/$f.json" ]; then
    echo "{}" >"$HOME/.pi/agent/$f.json"
  fi
done
if [ ! -f "$HOME/.pi/agent/caveman.json" ]; then
  echo '{"defaultLevel": "lite", "showStatus": true}' >"$HOME/.pi/agent/caveman.json"
fi
if [ ! -f "$HOME/.pi/agent/models.json" ]; then
  echo '{"providers": {}}' >"$HOME/.pi/agent/models.json"
fi
bash "$SCRIPT_DIR/inject-pi-extensions.sh"

# GitHub credentials: read-only, https-only, same contract as bwrap-pi.sh. No
# ~/.ssh, ~/.git-credentials or ssh-agent socket; the host's /run is a tmpfs.
# --no-git drops all of it, which is its enforcement.
GIT_BINDS=()
if [ "$NO_GIT" = false ]; then
  for p in "$HOME/.config/git" "$HOME/.config/gh"; do
    [ -e "$p" ] && GIT_BINDS+=(--ro-bind "$p" "$p")
  done
  [ -f "$HOME/.gitconfig" ] && GIT_BINDS+=(--ro-bind "$HOME/.gitconfig" "$HOME/.gitconfig")
fi

# GitHub policy layer (scripts/git-guards), as in the Pi sandbox. Bound read-only
# after the workspace bind, so it stays read-only even when the workspace is this repo.
GUARD_BIN="$SCRIPT_DIR/git-guards"
HOOKS_DIR="$GUARD_BIN/hooks"

# /etc/resolv.conf is a symlink into /run/systemd/resolve on systemd hosts, so
# the /run tmpfs would break name resolution.
RESOLV_BIND=()
[ -d /run/systemd/resolve ] && RESOLV_BIND=(--ro-bind /run/systemd/resolve /run/systemd/resolve)

# PI_BIN must name the raw packaged binary: pointing it at ~/.local/bin/pi or
# scripts/bwrap-pi.sh would re-enter a launcher or attempt a nested namespace.
SANDBOX_PATH="$GUARD_BIN:$PREFIX/bin:/usr/local/bin:/usr/bin:/bin"

POLICY_ARGS=(--setenv PATH "$SANDBOX_PATH")
if [ "$NO_GIT" = true ]; then
  POLICY_ARGS+=(--setenv PI_GIT_GUARD blocked)
  POLICY_ARGS+=(--setenv GIT_ALLOW_PROTOCOL file)
  POLICY_ARGS+=(--setenv GIT_TERMINAL_PROMPT 0)
  POLICY_ARGS+=(--setenv GH_CONFIG_DIR "$OD_STATE/gh-empty")
  # No credential carrier may survive: environment tokens, ssh/askpass hooks and
  # GIT_CONFIG_* (a host shell can carry an http.<url>.extraheader Authorization).
  POLICY_ARGS+=(--unsetenv SSH_AUTH_SOCK)
  POLICY_ARGS+=(--unsetenv GH_TOKEN --unsetenv GITHUB_TOKEN)
  POLICY_ARGS+=(--unsetenv GH_ENTERPRISE_TOKEN --unsetenv GITHUB_ENTERPRISE_TOKEN)
  POLICY_ARGS+=(--unsetenv GIT_CONFIG_COUNT --unsetenv GIT_CONFIG_KEY_0 --unsetenv GIT_CONFIG_VALUE_0)
  POLICY_ARGS+=(--unsetenv GIT_ASKPASS --unsetenv SSH_ASKPASS --unsetenv GIT_SSH_COMMAND)
else
  POLICY_ARGS+=(--setenv PI_GIT_GUARD restricted)
  # core.hooksPath for this session only, like a -c flag. The git wrapper
  # re-injects these on every invocation.
  POLICY_ARGS+=(--setenv GIT_CONFIG_COUNT 1)
  POLICY_ARGS+=(--setenv GIT_CONFIG_KEY_0 core.hooksPath)
  POLICY_ARGS+=(--setenv GIT_CONFIG_VALUE_0 "$HOOKS_DIR")
fi

# Every path here is writable state (the ~/.od root or the workspace) or inside
# the read-only design prefix.
OD_ENV=(
  --setenv OD_BIN "$OD_MJS"
  --setenv OD_NODE_BIN "$NODE"
  --setenv OD_INSTALLATION_DIR "$INSTALL_DIR"
  --setenv OD_RESOURCE_ROOT "$APP/resources"
  --setenv OD_DATA_DIR "$DATA_DIR"
  --setenv OD_AGENT_HOME "$AGENT_HOME"
  --setenv OD_BIND_HOST 127.0.0.1
  --setenv OD_PORT "$PORT"
  --setenv NODE_ENV production
  --setenv PI_BIN "$PI_BIN"
  --setenv PI_CODING_AGENT_DIR "$HOME/.pi/agent"
  --setenv XDG_CACHE_HOME "$OD_STATE/cache"
  --setenv XDG_CONFIG_HOME "$OD_STATE/config"
  --setenv XDG_DATA_HOME "$OD_STATE/data"
  --setenv XDG_STATE_HOME "$OD_STATE/state"
  --setenv TMPDIR "$OD_STATE/tmp"
)
# OD_SANDBOX_MODE is unset above and never set here. OD_USER_STATE_DIR stays
# unset too: it would move the deploy provider's Vercel/Cloudflare token file
# into ~/.od, which every agent here can read. Without it the file lives in the
# tmpfs home and is re-entered each session.

# A git worktree needs the main repository's .git read-write, as in bwrap-pi.sh.
WORKTREE_BINDS=()
if [ -n "$WORKSPACE" ] && [ -d "$WORKSPACE" ] \
  && GD="$(git -C "$WORKSPACE" rev-parse --git-dir 2>/dev/null)" \
  && GC="$(git -C "$WORKSPACE" rev-parse --git-common-dir 2>/dev/null)"; then
  GD_ABS="$(cd "$WORKSPACE" && cd "$GD" && pwd)"
  GC_ABS="$(cd "$WORKSPACE" && cd "$GC" && pwd)"
  if [ "$GD_ABS" != "$GC_ABS" ]; then
    WORKTREE_BINDS=(--bind "$GC_ABS" "$GC_ABS")
  fi
fi

# Unset all PIXI_*/CONDA_* and the pixi-activation env vars.
while IFS= read -r var; do
  unset "$var"
done < <(env | grep -oE '^(PIXI_|CONDA_)[^=]+')
unset INIT_CWD XML_CATALOG_FILES GSETTINGS_SCHEMA_DIR

echo "OpenDesign on http://127.0.0.1:$PORT (bubblewrap sandbox, Ctrl-C to stop)"
echo "  workspace  $WORKSPACE"
echo "  state      $OD_STATE (shared by every workspace)"

# Mount order is load-bearing, as in bwrap-pi.sh: read-only extra binds come
# before $WK_ARGS so the workspace wins inside itself; the guards and the design
# prefix are re-bound read-only after it; the packaged Pi tree is bound over the
# prefix read-write because Pi writes ~/.pi/agent/npm and models-store.json on
# every `pi --list-models`, with auth, trust, settings, models, caveman, mcp,
# mcp-auth and sessions bound from the host on top of it. ~/.pi/agent/intercom is a fresh
# tmpfs, keeping the pi-intercom broker private to this namespace. ~/.od is
# mounted after --tmpfs /home so it survives the tmpfs hiding the host's home.
exec bwrap \
  --ro-bind / / \
  --dev /dev \
  --proc /proc \
  --tmpfs /tmp \
  --tmpfs /home \
  --tmpfs /root \
  --tmpfs /run \
  "${RESOLV_BIND[@]}" \
  "${EXTRA_BINDS[@]}" \
  "${EXTRA_RO_BINDS[@]}" \
  "${WORKTREE_BINDS[@]}" \
  "${GIT_BINDS[@]}" \
  "${POLICY_ARGS[@]}" \
  "${OD_ENV[@]}" \
  "${WK_ARGS[@]}" \
  --ro-bind "$GUARD_BIN" "$GUARD_BIN" \
  --ro-bind "$PREFIX" "$PREFIX" \
  --bind "$PREFIX/home/.pi" "$HOME/.pi" \
  --bind "$HOME/.pi/agent/auth.json" "$HOME/.pi/agent/auth.json" \
  --bind "$HOME/.pi/agent/trust.json" "$HOME/.pi/agent/trust.json" \
  --bind "$HOME/.pi/agent/settings.json" "$HOME/.pi/agent/settings.json" \
  --bind "$HOME/.pi/agent/models.json" "$HOME/.pi/agent/models.json" \
  --bind "$HOME/.pi/agent/caveman.json" "$HOME/.pi/agent/caveman.json" \
  --bind "$HOME/.pi/agent/mcp.json" "$HOME/.pi/agent/mcp.json" \
  --bind "$HOME/.pi/agent/mcp-auth.json" "$HOME/.pi/agent/mcp-auth.json" \
  --bind "$HOME/.pi/agent/sessions" "$HOME/.pi/agent/sessions" \
  --tmpfs "$HOME/.pi/agent/intercom" \
  --bind "$OD_STATE" "$OD_STATE" \
  --die-with-parent \
  --unshare-all --share-net \
  -- "$NODE" "$OD_MJS" daemon start --serve-web --no-open --port "$PORT" "${OD_ARGS[@]}"

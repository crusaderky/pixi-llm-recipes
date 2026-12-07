#!/bin/bash
set -o errexit
set -o pipefail

# Start one Project Maya profile in the background, appending its output to maya.log in the
# current directory. A model name is required: one profile from maya.ini (a section or an
# alias), matched case-insensitively; only that model starts.
#
# The app tree, the engine the recipe compiled and the run configs live in the environment
# ($CONDA_PREFIX/opt/maya); the model files are symlinks there into ~/.cache/huggingface/hub --
# the same blobs llama-server -hf uses. So `pixi clean` or a recreated environment never costs
# a download: `pixi r install-maya <profile>` puts the links, the pack and the config back.
#
# A profile's first start downloads its files (~117 GB for Hy4-Flash · Maya-S with its n-gram
# table), links them and indexes them into a pack; `pixi run install-maya <profile>` does that
# without starting anything. Nothing is compiled: the engine came with the package.
#
# Maya listens on the port maya.ini says (`port`): llama-server owns 9931 and Strata 8082, so
# these do not collide. A port someone else owns is refused rather than taken over.

# --check-profile is internal to restart-maya.sh; everything else is either this script's
# model/port selector or an argument for maya.py.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT=""
PROFILE="${MAYA_PROFILE:-}"
CHECK_ONLY=0
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check-profile)
            CHECK_ONLY=1
            shift
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --profile)
            PROFILE="$2"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#*=}"
            shift
            ;;
        *)
            if [[ -z "${PROFILE}" && "$1" != --* ]]; then
                PROFILE="$1"
            else
                ARGS+=("$1")
            fi
            shift
            ;;
    esac
done
export MAYA_PROFILE="${PROFILE}"

if [[ -z "${PROFILE}" ]]; then
    echo "A model name is required: pixi run start-maya <profile> (or restart-maya <profile>)." >&2
    echo "Use a maya.ini section or alias, e.g. Hy4; matching ignores case." >&2
    exit 2
fi
# Resolve the name/alias before a restart stops anything or a port check starts a server.
# maya-run.py matches case-insensitively and lists the known names on a miss.
python "${SCRIPT_DIR}/maya-run.py" --print model > /dev/null
if [[ "${CHECK_ONLY}" == 1 ]]; then
    exit 0
fi

# --port here, then MAYA_PORT, then the profile -- the same order scripts/maya-run.py
# applies. The wrapper is asked rather than a number written here, so the health check below
# polls the port Maya is about to listen on.
if [[ -z "${PORT}" ]]; then
    PORT="${MAYA_PORT:-$(python "${SCRIPT_DIR}/maya-run.py" --print port 2> /dev/null || true)}"
fi
if [[ -z "${PORT}" ]]; then
    echo "No port to start on: set one in maya.ini (port = ...) or pass --port <n>." >&2
    exit 1
fi

LOG="$PWD/maya.log"
PIDFILE="${CONDA_PREFIX}/opt/maya/maya.pid"

# Any HTTP response means something is listening; only Maya's /health carries the model label
# and its own version, which llama-server's and Strata's do not.
server_is_up() {
    curl -s -o /dev/null "http://localhost:${PORT}/health"
}

if server_is_up; then
    if curl -s "http://localhost:${PORT}/health" | grep -q '"model_label"'; then
        echo "Maya is already running on port ${PORT}."
        exit 0
    fi
    echo "Port ${PORT} is in use by another server (llama-server, Strata, another Maya)." >&2
    echo "Stop it first (pixi run stop-llamacpp / stop-strata), then start Maya again." >&2
    exit 1
fi

echo "Logging to ${LOG}"
echo "The first start of a profile downloads its files and compiles its engine; see ${LOG}."
nohup python "${SCRIPT_DIR}/maya-run.py" --port "${PORT}" "${ARGS[@]}" >> "${LOG}" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" > "${PIDFILE}"

echo "Waiting for Maya on port ${PORT}..."
until server_is_up; do
    if ! kill -0 "${SERVER_PID}" 2> /dev/null; then
        echo "Maya exited before it came up; see ${LOG}" >&2
        exit 1
    fi
    sleep 1
done

echo "Maya is ready: http://127.0.0.1:${PORT}/  (OpenAI API: http://127.0.0.1:${PORT}/v1)"

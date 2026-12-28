#!/bin/bash
set -o errexit
set -o pipefail

# Prepare everything one profile needs without starting it: the model files into the shared
# Hugging Face cache, symlinks to them under the environment's opt/maya/models/<size>/, and
# beside them the pack Maya indexes and the run config it writes. The engine itself is already
# in the package: nothing here compiles, and nothing is pip-installed.
#
# The first argument names one profile from maya.ini (a section or an alias); several profiles
# share this env, each with its own engine, run config and preparation record.
#
# This is also the command that applies a change to a setting maya.py only reads when it
# prepares (`context`, `drafting`, `no-vision`, ...). `--` forwards anything else to Maya's
# own setup, e.g. `pixi run maya-install Hy4.1 -- --repack`.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$PWD/maya.log"

PROFILE="${MAYA_PROFILE:-}"
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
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

echo "Logging to ${LOG}"
python "${SCRIPT_DIR}/run.py" --no-start "${ARGS[@]}" 2>&1 | tee -a "${LOG}"

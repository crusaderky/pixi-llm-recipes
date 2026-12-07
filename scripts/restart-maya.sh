#!/bin/bash
set -o errexit
set -o pipefail

# Stop the running Maya server and start the named model again. A model name is required;
# start-maya.sh validates it (case-insensitively against maya.ini's sections and aliases)
# before this script touches the old server, so a missing or misspelled name is a no-op.
#
# `--check-profile` runs that validation and the argument parsing without starting anything.
# The arguments are then passed unchanged to both passes of start-maya.sh.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

bash "${SCRIPT_DIR}/start-maya.sh" --check-profile "$@"
bash "${SCRIPT_DIR}/stop-maya.sh"
exec bash "${SCRIPT_DIR}/start-maya.sh" "$@"

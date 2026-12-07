#!/bin/bash
set -o errexit
set -o pipefail

# Stop the running Strata server and start the named model again. A model name is required;
# start.sh validates it (case-insensitively against strata.ini's sections and aliases)
# before this script touches the old server, so a missing or misspelled name is a no-op.
#
# `--check-profile` runs that validation and the argument parsing without starting anything.
# The arguments are then passed unchanged to both passes of start.sh.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

bash "${SCRIPT_DIR}/start.sh" --check-profile "$@"
bash "${SCRIPT_DIR}/stop.sh"
exec bash "${SCRIPT_DIR}/start.sh" "$@"

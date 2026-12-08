#!/bin/bash
set -o errexit
set -o pipefail

# Stop the running Strata server and start the named model again. start.sh validates the
# name against strata.ini's sections and aliases before anything is stopped, so a missing or
# misspelled name is a no-op.  `--check-profile` runs that validation and the argument
# parsing without starting anything.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

bash "${SCRIPT_DIR}/start.sh" --check-profile "$@"
bash "${SCRIPT_DIR}/stop.sh"
exec bash "${SCRIPT_DIR}/start.sh" "$@"

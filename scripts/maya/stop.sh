#!/bin/bash
set -o errexit
set -o pipefail

# Stop Maya. SIGTERM is what it expects: the wrapper stops the server and the engine with itself
# (the pid file start.sh writes holds that process). A Maya started from another conda env
# -- or before the pid file existed -- is still found by its command line.

PIDFILE="${CONDA_PREFIX}/opt/maya/maya.pid"
# the wrapper running maya.py in-process, a bare maya.py, and the engine it runs
# (build/maya-hy4, or another build*/ folder); anchor the Python paths to argv[0:2] so
# a shell command that merely mentions run.py is not matched
PATTERN='(^|/)python[0-9.]* [^ ]*(scripts/maya/run|opt/maya/maya)\.py( |$)|^[^ ]*/opt/maya/build[^/]*/maya'

# The pid file sits in the shared prefix, so a pid written inside another PID namespace (a pi
# sandbox) can name a different process here: the command line has to match too.
is_maya() {
    tr '\0' ' ' < "/proc/${1}/cmdline" 2> /dev/null | grep -qE "${PATTERN}"
}

found=0
if [[ -f "${PIDFILE}" ]]; then
    pid="$(cat "${PIDFILE}")"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2> /dev/null; then
        if is_maya "${pid}"; then
            echo "Sending SIGTERM to Maya (pid ${pid})..."
            kill "${pid}" || true
            found=1
        else
            echo "maya.pid holds pid ${pid}, which is not a Maya process here (another PID namespace); going by the command line"
        fi
    fi
fi

if pkill -f "${PATTERN}"; then
    found=1
fi

if [[ "${found}" -eq 0 ]]; then
    echo "Maya is not running"
    rm -f "${PIDFILE}"
    exit 0
fi

i=0
while [[ $i -lt 300 ]] && pgrep -f "${PATTERN}" > /dev/null; do
    sleep 0.1
    i=$((i + 1))
done

if pgrep -f "${PATTERN}" > /dev/null; then
    echo "Sending SIGKILL"
    pkill -9 -f "${PATTERN}" || true
fi

rm -f "${PIDFILE}"
echo "Maya stopped"

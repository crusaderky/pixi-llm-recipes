#!/bin/bash
set -o errexit
set -o nounset

# --port (default 9931) and --host-ram (default: no cap) are consumed here;
# everything else goes to llama-server verbatim.
PORT=9931
HOST_RAM=
LLAMA_EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --host-ram)
            HOST_RAM="$2"
            shift 2
            ;;
        --host-ram=*)
            HOST_RAM="${1#*=}"
            shift
            ;;
        *)
            LLAMA_EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# Any HTTP response means the server is up. Not nc, which does not exist on Windows.
server_is_up() {
    curl -s -o /dev/null "http://localhost:${PORT}/health"
}

if server_is_up; then
    echo "llama-server is already running on port ${PORT}."
    exit 0
fi

# --host-ram simulates a host with less RAM than this one actually has, through
# a transient systemd user scope with a cgroup v2 memory limit: RLIMIT_RSS is
# unenforced and RLIMIT_AS caps address space, so only a cgroup accounts page
# cache. Swap is disabled for the scope.
#
#  - Page cache is charged to whichever cgroup first faulted a page in and is
#    never re-charged, so weights left by an earlier run are free to this one.
#    Start from a cold cache (`sudo sysctl -w vm.drop_caches=3`) for a faithful
#    measurement.
#  - mlock'd weights (`load-mode = mlock` in models.ini) and CUDA pinned host
#    buffers are unreclaimable: if they do not fit under the cap, the kernel
#    OOM-kills llama-server instead of paging. Simulate low RAM against
#    `load-mode = mmap`.
LAUNCH_PREFIX=()
if [[ -n "$HOST_RAM" ]]; then
    if ! command -v systemd-run > /dev/null 2>&1; then
        echo "--host-ram needs systemd-run (cgroup v2 memory limits); not available here." >&2
        exit 1
    fi
    # One probe for the three failure modes: no systemd user manager, no memory
    # controller delegated to the user slice, bad size syntax.
    if ! systemd-run --user --scope --collect -q \
        -p "MemoryMax=${HOST_RAM}" -p MemorySwapMax=0 -- true > /dev/null 2>&1; then
        echo "--host-ram=${HOST_RAM} was rejected by systemd. It needs a running systemd" >&2
        echo "user manager with the memory controller delegated to the user slice, and a" >&2
        echo "size systemd understands (bytes, or a K/M/G/T suffix, or a % of total RAM)." >&2
        exit 1
    fi
    LAUNCH_PREFIX=(
        systemd-run --user --scope --collect -q
        --unit "llama-server-${PORT}"
        -p "MemoryMax=${HOST_RAM}" -p MemorySwapMax=0 --
    )
    echo "Simulating a ${HOST_RAM} host: llama-server runs in llama-server-${PORT}.scope"
    echo "(MemoryMax=${HOST_RAM}, swap disabled). Inspect it with:"
    echo "  systemctl --user status llama-server-${PORT}.scope"
fi

# --log-file would hide the startup output that lands in llama-server.log.
"${LAUNCH_PREFIX[@]}" llama-server --models-preset models.ini --models-max 1 --port "${PORT}" "${LLAMA_EXTRA_ARGS[@]}" > llama-server.log 2>&1 &
SERVER_PID=$!

echo "Logging to llama-server.log"
echo "Waiting for server to start on port ${PORT}..."
until server_is_up; do
    if ! kill -0 "${SERVER_PID}" 2> /dev/null; then
        echo "llama-server exited before it came up; see llama-server.log" >&2
        if [[ -n "$HOST_RAM" ]]; then
            echo "With --host-ram set it may have been OOM-killed by the cgroup; check" >&2
            echo "  journalctl --user -u llama-server-${PORT}.scope" >&2
        fi
        exit 1
    fi
    sleep 0.1
done

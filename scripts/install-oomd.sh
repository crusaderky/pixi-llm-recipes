#!/bin/bash
# Stop systemd-oomd from killing the whole login session when a big model loads.
#
# Ubuntu ships /usr/lib/systemd/system/user@.service.d/10-oomd-user-service-defaults.conf
# with ManagedOOMMemoryPressure=kill and a 50% limit: once the user@<uid>.service
# subtree stays above 50% with reclaim activity, oomd SIGKILLs a cgroup under it.
# The candidate is init.scope, where systemd --user runs, so the kill takes
# gnome-shell, the X server and the model down with it.
#
# A model trips it, not a leak: page cache is charged to the cgroup that read it
# and stays charged after that process exits, so a couple of starts hold the
# session above the limit. No --vram-reserve-mib, quant or context setting avoids it.
#
# The drop-in sets ManagedOOMMemoryPressure=auto, which makes oomd neither monitor
# nor choose the unit; the kernel's own OOM killer stays the backstop and kills a
# process instead of the session. Undo with:
#
#   sudo rm /etc/systemd/system/user@.service.d/90-oomd-user-session.conf
#   sudo systemctl daemon-reload
#
# No-op without systemd-oomd; idempotent; sudo when not already root.
set -o errexit
set -o nounset

DROPIN=/etc/systemd/system/user@.service.d/90-oomd-user-session.conf
CONTENT="# Installed by pixi-llm-recipes (pixi run install / install-oomd).
# Keep the login session out of systemd-oomd's reach: a ~30 GB model in RAM plus the
# page cache of the GGUF it read trips the session's 50% memory-pressure limit, and
# the cgroup oomd kills for that can be init.scope -- which takes the X server and
# the whole desktop with it.
[Service]
ManagedOOMMemoryPressure=auto"

if ! command -v systemctl > /dev/null || [ ! -d /run/systemd/system ]; then
  echo "Not a systemd host; nothing to configure."
  exit 0
fi
if ! systemctl cat systemd-oomd.service > /dev/null 2>&1; then
  echo "systemd-oomd is not installed; nothing to configure."
  exit 0
fi

SUDO=""
if [ "$(id -u)" != "0" ]; then
  SUDO="sudo"
fi

if [ -e "$DROPIN" ] && [ "$(cat "$DROPIN")" = "$CONTENT" ]; then
  echo "Session memory-pressure policy is already configured in $DROPIN."
else
  echo "Installing $DROPIN (the login session stops being an oomd kill candidate)"
  $SUDO mkdir -p "$(dirname "$DROPIN")"
  printf '%s\n' "$CONTENT" | $SUDO tee "$DROPIN" > /dev/null
  $SUDO systemctl daemon-reload
  echo "Installed."
fi

# A later-sorting drop-in or a `kill` on an ancestor slice still arms oomd against
# the session: an ancestor's policy makes descendants candidates regardless.
SESSION="user@$(id -u).service"
EFFECTIVE="$($SUDO systemctl show "$SESSION" -p ManagedOOMMemoryPressure --value)"
ARMED=false
if [ "$EFFECTIVE" = kill ]; then
  echo "WARNING: $SESSION still reports ManagedOOMMemoryPressure=kill." >&2
  echo "         Check the other drop-ins: $SUDO systemctl cat $SESSION" >&2
  ARMED=true
fi
for unit in user.slice "user-$(id -u).slice" -.slice; do
  if [ "$($SUDO systemctl show "$unit" -p ManagedOOMMemoryPressure --value 2> /dev/null || true)" = kill ]; then
    echo "WARNING: $unit is also an oomd kill candidate; a session on 'auto' can still be killed under it." >&2
    ARMED=true
  fi
done
if [ "$ARMED" = true ]; then
  echo "The login session is still reachable by systemd-oomd; see the warnings above." >&2
  exit 1
fi
echo "The login session is no longer a systemd-oomd kill candidate (effective: ${EFFECTIVE:-unknown})."

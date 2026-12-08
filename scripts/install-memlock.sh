#!/bin/bash
# Raise the locked-memory limit (RLIMIT_MEMLOCK / `ulimit -l`) so llama-server
# can mlock model weights into RAM.
#
# `mlock = true` (see models.ini) is a no-op under the stock Ubuntu default of
# 8192 KiB. This installs /etc/security/limits.d/99-memlock.conf granting
# unlimited locked memory to all users. PAM applies limits.d only at login, so
# log out and back in (or reboot) afterwards. Idempotent; sudo when not root.
set -o errexit
set -o nounset

LIMITS=/etc/security/limits.d/99-memlock.conf
CONTENT="# Installed by pixi-llm-recipes (pixi run install / install-memlock).
# Allow llama-server --mlock to lock multi-GiB model weights into RAM.
*     soft    memlock    unlimited
*     hard    memlock    unlimited
root  soft    memlock    unlimited
root  hard    memlock    unlimited"

if [ -e "$LIMITS" ] && [ "$(cat "$LIMITS")" = "$CONTENT" ]; then
  echo "Locked-memory limit is already configured in $LIMITS."
else
  SUDO=""
  if [ "$(id -u)" != "0" ]; then
    SUDO="sudo"
  fi
  echo "Installing locked-memory limit to $LIMITS"
  printf '%s\n' "$CONTENT" | $SUDO tee "$LIMITS" > /dev/null
  echo "Locked-memory limit installed."
fi

if [ "$(ulimit -l)" != "unlimited" ]; then
  echo
  echo "NOTE: this shell still has 'ulimit -l' = $(ulimit -l) KiB. Log out and"
  echo "back in (or reboot) for the new unlimited locked-memory limit to apply."
fi

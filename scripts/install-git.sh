#!/bin/bash
# Set up GitHub groundwork for agent sessions. Idempotent: reruns never create a
# second token or any other duplicate state.
#
# The non-destructive policy layer needs no install: it lives in
# scripts/git-guards/ and the pi launchers inject it per-session via
# core.hooksPath.
#
# Groundwork:
# - gh authentication: `gh auth login` only when no token exists at all; a
#   stored-but-broken token gets `gh auth refresh`. Both interactive steps are
#   skipped on CI (the device flow has no browser); export GH_TOKEN there.
# - `gh auth setup-git` https credential helper, only when not configured yet.
# - git identity, only for keys still missing, from the GitHub profile (noreply
#   address when the profile hides one); unset when the profile is unreachable.
set -o errexit
set -o nounset

# `gh auth login` stores the token in the keyring unless --insecure-storage is
# passed, and a keyring token is invisible inside the bwrap sandbox. Probe for
# the flag so older gh versions, where plain hosts.yml was the default, work too.
GH_LOGIN_FLAGS=()
if gh help auth login 2> /dev/null | grep -q -- --insecure-storage; then
  GH_LOGIN_FLAGS=(--insecure-storage)
fi

# Decided by the CI environment, not by a tty: the device flow needs a browser.
ON_CI=false
if [ "${CI:-false}" = true ] || [ -n "${GITHUB_ACTIONS:-}" ]; then
  ON_CI=true
fi

echo "== GitHub authentication =="
if gh auth status -h github.com > /dev/null 2>&1; then
  echo "Already authenticated to github.com; keeping the existing token."
elif [ "$ON_CI" = true ]; then
  echo "Running on CI: skipping interactive GitHub authentication (the device flow"
  echo "needs a browser). Export GH_TOKEN in the workflow to authenticate."
elif gh auth token -h github.com > /dev/null 2>&1; then
  echo "Stored GitHub token is present but not working; refreshing it (no new token)."
  gh auth refresh -h github.com
else
  echo "No GitHub credentials found; running 'gh auth login' (this creates one token)."
  gh auth login -h github.com "${GH_LOGIN_FLAGS[@]}"
fi

# A keyring token (the current default, or `gh auth login --secure-storage` on
# older versions) leaves the sandbox with no token, and every push fails with
# "could not read Username". Re-store the working token in plain storage: no new
# token, no browser.
HOSTS_FILE="${GH_CONFIG_DIR:-$HOME/.config/gh}/hosts.yml"
if [ -f "$HOSTS_FILE" ] && grep -q 'user:' "$HOSTS_FILE" 2> /dev/null \
   && ! grep -q 'oauth_token' "$HOSTS_FILE" 2> /dev/null; then
  echo "Token lives in the system keyring, which the bwrap sandbox cannot read"
  echo "(/run is hidden); re-storing it in plain hosts.yml storage."
  GH_TOKEN_VALUE="$(gh auth token -h github.com)"
  GH_USER="$(gh api user --jq .login)"
  gh auth logout -h github.com -u "$GH_USER"
  printf '%s\n' "$GH_TOKEN_VALUE" | gh auth login "${GH_LOGIN_FLAGS[@]}" --with-token
  echo "Token re-stored in $HOSTS_FILE."
fi

echo "== git https credential helper =="
if [ "$(git config --global --get credential.https://github.com.helper)" = "!gh auth git-credential" ]; then
  echo "gh credential helper already configured."
else
  gh auth setup-git
  echo "Configured 'gh auth git-credential' as the https credential helper."
fi

echo "== git identity =="
if git config --global --get user.name > /dev/null 2>&1; then
  echo "user.name already set ($(git config --global --get user.name))."
elif gh api user > /dev/null 2>&1; then
  NAME="$(gh api user --jq '.name // .login')"
  git config --global user.name "$NAME"
  echo "Set user.name = $NAME"
else
  echo "GitHub profile unreachable (no usable token); leaving user.name unset."
fi
if git config --global --get user.email > /dev/null 2>&1; then
  echo "user.email already set ($(git config --global --get user.email))."
elif gh api user > /dev/null 2>&1; then
  EMAIL="$(gh api user --jq '.email // empty')"
  if [ -z "$EMAIL" ]; then
    EMAIL="$(gh api user --jq '(.id | tostring) + "+" + .login + "@users.noreply.github.com"')"
  fi
  git config --global user.email "$EMAIL"
  echo "Set user.email = $EMAIL"
else
  echo "GitHub profile unreachable (no usable token); leaving user.email unset."
fi

echo "GitHub groundwork complete (policy hooks need no install: scripts/git-guards/hooks)."

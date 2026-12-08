#!/usr/bin/env bash
set -euo pipefail

# Installs the pre-built herdr binary (Linux; Windows is build.bat).
# VERSION_STABLE and the SHA256_* values come from recipe.yaml.

ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|amd64) TARGET="linux-x86_64"; EXPECTED_SHA256="${SHA256_STABLE_X86_64}" ;;
    aarch64|arm64) TARGET="linux-aarch64"; EXPECTED_SHA256="${SHA256_STABLE_AARCH64}" ;;
    *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

URL="https://github.com/herdrdev/herdr/releases/download/v${VERSION_STABLE}/herdr-${TARGET}"

echo "Downloading ${URL}"
curl -fsSL --retry 3 --connect-timeout 10 --max-time 120 "${URL}" -o herdr

echo "Verifying sha256..."
echo "${EXPECTED_SHA256}  herdr" | sha256sum -c - --strict

chmod +x herdr
mkdir -p "${PREFIX}/bin"
mv herdr "${PREFIX}/bin/herdr"

echo "herdr installed to ${PREFIX}/bin/herdr"

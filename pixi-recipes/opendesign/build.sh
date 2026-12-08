#!/usr/bin/env bash
set -euo pipefail

# Reproduces the daemon/static-web build stage of OpenDesign's own production
# Dockerfile (deploy/Dockerfile at the pinned tag) with conda Node + pnpm.

# rattler-build extracts the source into <work>/open-design
# (source.target_directory), but SRC_DIR has moved between versions, so both
# layouts are accepted.
SRC="${SRC_DIR}/open-design"
if [ ! -f "${SRC}/pnpm-workspace.yaml" ]; then
    SRC="${SRC_DIR}"
fi
if [ ! -f "${SRC}/pnpm-workspace.yaml" ] || [ ! -f "${SRC}/apps/daemon/package.json" ]; then
    echo "could not find the OpenDesign source root under ${SRC_DIR}" >&2
    exit 1
fi
cd "${SRC}"

# Everything pnpm writes stays inside the throwaway work area: rattler-build
# redirects HOME to the build tree, and the agent sandbox mounts $HOME as tmpfs.
export PNPM_HOME="${SRC}/.pnpm-home"
export npm_config_store_dir="${SRC}/.pnpm-store"
export npm_config_cache="${SRC}/.npm-cache"
export XDG_CACHE_HOME="${SRC}/.cache"
export XDG_DATA_HOME="${SRC}/.local-share"
export PATH="${PNPM_HOME}:${PATH}"
mkdir -p "${PNPM_HOME}"

export CI=true
export NODE_ENV=production
# node-gyp: use the conda Python/toolchain and never reach for a system compiler.
export npm_config_python="${PYTHON:-$(command -v python3)}"
# apps/desktop is never built or deployed here.
export ELECTRON_SKIP_BINARY_DOWNLOAD=1
export npm_config_electron_skip_binary_download=1
# The static web export can exceed the default heap; upstream allows 4 GiB.
export NODE_OPTIONS="--max-old-space-size=4096"

echo "=== pnpm install --frozen-lockfile ==="
pnpm install --frozen-lockfile

# better-sqlite3's install script prefers prebuild-install, whose tarball is not
# covered by the lockfile's integrity hash. Compile the pinned package source with
# the conda toolchain instead. build_from_source is scoped to this one command:
# sharp treats any non-empty value as a request to compile sharp as well.
echo "=== rebuild better-sqlite3 from pinned source ==="
rm -rf "${SRC}/.npm-cache/_prebuilds"
npm_config_build_from_source=true pnpm --filter @open-design/daemon rebuild better-sqlite3

echo "=== build @open-design/daemon ==="
pnpm --filter @open-design/daemon build
echo "=== build @open-design/web (static export -> apps/web/out) ==="
pnpm --filter @open-design/web build

DEPLOY="${SRC}/deploy/daemon"
rm -rf "${DEPLOY}"
echo "=== deploy production daemon ==="
pnpm --filter @open-design/daemon deploy --legacy --prod "${DEPLOY}"

APP="${PREFIX}/opt/opendesign"
rm -rf "${APP}"
mkdir -p "${APP}/apps/web"

# PROJECT_ROOT is <app>, STATIC_DIR is <app>/apps/web/out
# (apps/daemon/src/server.ts).
cp -a "${DEPLOY}" "${APP}/apps/daemon"
cp -a "${SRC}/apps/web/out" "${APP}/apps/web/out"

# Bundled resources, laid out under resources/ the way the daemon resolves each
# tree when OD_RESOURCE_ROOT points here (resolveDaemonResourceDir in
# apps/daemon/src/daemon-paths.ts + server.ts).
RES="${APP}/resources"
# source->dest pairs, one per upstream BUNDLED_RESOURCE_TREES entry
# (tools/pack/src/resources/index.ts).
declare -a RESOURCE_TREES=(
    "skills:skills"
    "design-templates:design-templates"
    "design-systems:design-systems"
    "craft:craft"
    "plugins/_official:plugins/_official"
    "plugins/registry:plugins/registry"
    "assets/frames:frames"
    "assets/community-pets:community-pets"
    "prompt-templates:prompt-templates"
    "data/plugin-previews:data/plugin-previews"
)
for pair in "${RESOURCE_TREES[@]}"; do
    from="${pair%%:*}"; to="${pair#*:}"
    mkdir -p "$(dirname "${RES}/${to}")"
    cp -a "${SRC}/${from}" "${RES}/${to}"
done

# Resource-drift tripwire: a renamed source already fails loudly (set -e + cp
# of a missing path), but an upstream-added tree would be dropped silently.
# Assert every installed tree is non-empty and that the number of trees declared
# upstream equals the number this script installs. grep/sed arithmetic only --
# no jq, no node.
for pair in "${RESOURCE_TREES[@]}"; do
    to="${pair#*:}"
    if [ -z "$(ls -A "${RES}/${to}" 2>/dev/null)" ]; then
        echo "resource tree ${to} is empty after install" >&2
        exit 1
    fi
done
IDX="${SRC}/tools/pack/src/resources/index.ts"
declared="$(sed -n '/const BUNDLED_RESOURCE_TREES = \[/,/^] as const;/p' "${IDX}" | grep -c '{ from:')"
if [ "${declared}" -ne "${#RESOURCE_TREES[@]}" ]; then
    echo "resource drift: ${IDX} declares ${declared} BUNDLED_RESOURCE_TREES but build.sh installs ${#RESOURCE_TREES[@]}" >&2
    echo "update RESOURCE_TREES in build.sh to match upstream before packaging" >&2
    exit 1
fi

# Strip dev/build intermediates, mirroring the Dockerfile's cleanup.
DM="${APP}/apps/daemon/node_modules"
rm -rf "${DM}/.cache" "${DM}/@types"
rm -rf "${DM}"/.pnpm/@types+* || true
rm -rf "${DM}"/.pnpm/better-sqlite3@*/node_modules/better-sqlite3/deps || true
rm -rf "${DM}"/.pnpm/better-sqlite3@*/node_modules/better-sqlite3/src || true
# The source rebuild leaves Makefiles, static libraries, object files and a test
# extension under build/. Keep only the addon better-sqlite3 loads; prebuilt
# installs already have this exact minimal layout.
for sqlite_build in "${DM}"/.pnpm/better-sqlite3@*/node_modules/better-sqlite3/build; do
    [ -d "${sqlite_build}" ] || continue
    find "${sqlite_build}" -mindepth 1 -maxdepth 1 ! -name Release -exec rm -rf '{}' +
    find "${sqlite_build}/Release" -mindepth 1 -maxdepth 1 ! -name better_sqlite3.node -exec rm -rf '{}' +
done

# Remove host absolute paths: pnpm records the build work area's store path in
# .modules.yaml and writes a NODE_PATH into every .bin shim. The prod daemon
# resolves modules through dist/ and never reads .bin/.
rm -f "${DM}/.modules.yaml"
find "${DM}" -type d -name .bin -prune -exec rm -rf '{}' +

# Drop native payload that cannot load on this linux-x86_64-only package:
# onnxruntime picks bin/napi-v3/<platform>/<arch> and node-pty's
# loadNativeModule() picks prebuilds/${platform}-${arch}. node-pty ships no
# linux-x64 prebuild at all, so its whole prebuilds/ tree is dead here.
#
# napi-v3/linux/arm64 (34 MiB) is equally unloadable but left in: the installed
# tree is already under the ~1 GiB guardrail at 960 MiB, so it is the first lever
# to pull if that changes.
rm -rf "${DM}"/.pnpm/onnxruntime-node@*/node_modules/onnxruntime-node/bin/napi-v3/darwin
rm -rf "${DM}"/.pnpm/onnxruntime-node@*/node_modules/onnxruntime-node/bin/napi-v3/win32
rm -rf "${DM}"/.pnpm/node-pty@*/node_modules/node-pty/prebuilds/darwin-*
rm -rf "${DM}"/.pnpm/node-pty@*/node_modules/node-pty/prebuilds/win32-*

find "${DM}" -type d \( \
    -name test -o -name tests -o -name "__tests__" -o \
    -name docs -o -name doc -o -name example -o -name examples -o \
    -name ".github" \
    \) -prune -exec rm -rf '{}' +
# READMEs/changelogs go; licenses and third-party notices stay.
find "${DM}" -type f \( -name "*.md" -o -name "*.markdown" \) \
    ! -iname 'licen[cs]e*' ! -iname 'notice*' ! -iname '*third*party*' ! -iname 'copying*' \
    -delete
find "${DM}" -type f \( \
    -name "*.d.ts" -o -name "*.d.cts" -o -name "*.d.mts" -o \
    -name "*.map" -o -name "*.tsbuildinfo" -o -name "binding.gyp" \
    \) -delete

# The daemon's dist/ ships declaration files and sourcemaps it never loads at
# runtime; strip them and the tsc build intermediates. Third-party *.ts sources
# under node_modules stay: a dep's published src/*.ts can be its entry point.
find "${APP}/apps/daemon/dist" -type f \( \
    -name "*.d.ts" -o -name "*.d.cts" -o -name "*.d.mts" -o \
    -name "*.map" -o -name "*.tsbuildinfo" \
    \) -delete
find "${APP}/apps/daemon" -maxdepth 1 -type f -name "*.tsbuildinfo" -delete

# Verify the deployed addon after all cleanup, under the build's Node 24 ABI.
echo "=== smoke-test deployed better-sqlite3 ==="
node - "${DM}/better-sqlite3" <<'JS'
const Database = require(process.argv[2]);
const db = new Database(":memory:");
const row = db.prepare("SELECT sqlite_version() AS version").get();
db.close();
console.log(`better-sqlite3 loaded; SQLite ${row.version}`);
JS

# Relative symlink for prefix portability. Upstream names this binary `od`, which
# in a conda env would shadow coreutils' octal dump.
mkdir -p "${PREFIX}/bin"
chmod +x "${APP}/apps/daemon/bin/od.mjs"
ln -sf "../opt/opendesign/apps/daemon/bin/od.mjs" "${PREFIX}/bin/opendesign"

echo "opendesign installed to ${APP}"

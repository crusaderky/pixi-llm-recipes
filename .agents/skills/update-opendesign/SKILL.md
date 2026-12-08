---
name: update-opendesign
description: Update the opendesign conda recipe to the latest OpenDesign release — bump the source tag pin and its archive SHA-256, re-sync the pnpm pin the lockfile demands, re-validate the bundled resource trees, rebuild the design env and run the smoke tests. Use when asked to "update opendesign", "bump OpenDesign", or "update the design environment".
compatibility: Requires network access to github.com (git ls-remote, gh api) and codeload.github.com (the source archive, for its SHA-256). Rebuild and smoke test need Linux x86-64 and `ss` from iproute2. Designed for the pixi-llm-recipes project.
allowed-tools: Bash Read Edit
---

`pixi-recipes/opendesign/` is a **source** recipe that reproduces upstream's
`deploy/Dockerfile` without Docker and without Electron, so **a version bump moves the build
script's assumptions, not just a string**. Node 24 is the only runtime dependency; nothing is
downloaded when `od` starts.

## What a bump touches

| pin                                   | where                                               | new value from                                                                                                                             |
| ------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `version`                             | `context:` in `pixi-recipes/opendesign/recipe.yaml` | the newest `open-design-v<version>` tag, prefix stripped — **never** the root `package.json` `version` (which is `0.25.1` at tag `0.27.0`) |
| `sha256`                              | `source:`                                           | `sha256sum` of the archive at exactly the `source:` URL, computed after downloading                                                        |
| `pnpm_version`                        | `context:`                                          | root `package.json` `packageManager` **at that tag** (must also satisfy that tag's `engines.pnpm` range)                                   |
| `upstream_reported_version`           | the commented line in `context:`                    | root `package.json` `version` at that tag (documents the tag↔version mapping)                                                              |
| `nodejs >=24,<25` (build **and** run) | `requirements:`                                     | root, `apps/daemon` and `apps/web` `engines.node` (`~24` at the current pin)                                                               |
| `RESOURCE_TREES` in `build.sh`        | only if Phase 2 shows the tree list moved           | upstream `tools/pack/src/resources/index.ts` → `BUNDLED_RESOURCE_TREES`                                                                    |

Leave alone: `build.number` (stays `0`), `package.name`, `source.target_directory`, the
`build.skip` platform gate, `license_file`, and the `design` environment's feature list in
`pixi.toml`.

**Guardrails — violating any item means STOP, not update:**

> ⚠ **Tags only, from `refs/tags/`, `open-design-v*` only.** Never `main`, never a commit SHA,
> never a tag read off a release title, and never the marketing version in `package.json` as the
> conda `version:`. The candidate must be strictly newer than the current pin, and `prerelease`
> / `draft` releases are skipped unless the current pin is itself one.

> ⚠ **The SHA-256 is computed, never copied.** Download the archive from the exact URL the recipe
> fetches and hash it: GitHub regenerates these tarballs, so a stale digest fails the build and a
> guessed one packages something nobody reviewed.

> ⚠ **`pnpm_version` comes from the same tag, never independently.** `pnpm install
> --frozen-lockfile` accepts only the `packageManager` pnpm that matches the committed
> `pnpm-lock.yaml`.

> ⚠ **Never weaken a tripwire to make a build pass.** The recipe fails on purpose at: the
> resource-tree count cross-check against `BUNDLED_RESOURCE_TREES`, the empty-installed-tree
> check, the `require("better-sqlite3")` ABI probe run after all cleanup, and the smoke test's
> "no pnpm / node-gyp / gcc / make / python in the prefix" assertion. Fix the recipe to match
> upstream; report the drift.

> ⚠ **A version bump changes pins, not code.** Do not touch `build.sh`,
> `scripts/smoke-opendesign.sh` or `pixi.toml` unless Phase 2/4/5 shows a real interface break,
> and say what broke before rewriting anything.

> ⚠ **`better-sqlite3` stays compiled from pinned source.** The
> `npm_config_build_from_source=true pnpm --filter @open-design/daemon rebuild better-sqlite3`
> step is required: `prebuild-install`'s Debian tarball is not covered by the lockfile's
> integrity hash. Never export `npm_config_build_from_source` globally — `sharp` treats any
> non-empty value as a request to compile itself too.

## Phase 1 — the target version

```bash
git ls-remote --tags --refs https://github.com/nexu-io/open-design.git \
  | awk '$2 ~ /^refs\/tags\/open-design-v/ { sub("^refs/tags/", "", $2); sub("^open-design-v", "", $2); print $2 }' \
  | sort -V | tail -8
gh api repos/nexu-io/open-design/releases \
  --jq '.[0:6][] | "\(.tag_name) prerelease=\(.prerelease) draft=\(.draft) published=\(.published_at)"'
```

Then read the release notes of **every** version between the current pin and the candidate.
What matters for this recipe:

- a new or renamed **bundled resource root** (`BUNDLED_RESOURCE_TREES`);
- a **Node or pnpm** bump (`engines.node`, `packageManager`);
- a new **native module** (a second `.node` addon, or a package shipping `prebuilds/` or
  `bin/napi-v3/` payload that has to be trimmed or probed);
- a change to **`deploy/Dockerfile`**'s build order or cleanup list — `build.sh` mirrors it;
- a change to the **daemon's on-disk layout** (`bin/od.mjs`, `dist/`, `apps/web/out`) or to the
  `OD_*` names the packaged tree has to satisfy (`OD_RESOURCE_ROOT`, `OD_DATA_DIR`).

## Phase 2 — fetch the tag and derive every pin

```bash
V=open-design-v0.28.0                                    # the Phase 1 candidate
REPO=$PWD                                                # the repo root; Phase 5 returns here
W=/tmp/od-update; rm -rf "$W"; mkdir -p "$W"; cd "$W"
URL=https://github.com/nexu-io/open-design/archive/refs/tags/$V.tar.gz
curl -fsSL -o src.tar.gz "$URL" && sha256sum src.tar.gz  # → recipe.yaml `sha256`
tar xzf src.tar.gz && SRC="$PWD/open-design-$V"          # GitHub prefixes the dir with the repo name
node -e 'const p=require(process.argv[1]+"/package.json");
  console.log("version:", p.version, "| packageManager:", p.packageManager, "| engines:", JSON.stringify(p.engines))' "$SRC"
node -e 'const d=require(process.argv[1]+"/apps/daemon/package.json");
  console.log("engines:", JSON.stringify(d.engines), "| better-sqlite3:", d.dependencies["better-sqlite3"], "| node-pty:", d.dependencies["node-pty"])' "$SRC"
sed -n '/const BUNDLED_RESOURCE_TREES = \[/,/^] as const;/p' "$SRC/tools/pack/src/resources/index.ts"
```

Diff the files this recipe's assumptions live in, rather than extracting the previous tag too:

```bash
RAW=https://raw.githubusercontent.com/nexu-io/open-design
OLD=open-design-v0.27.0                              # the currently pinned tag
for f in package.json deploy/Dockerfile tools/pack/src/resources/index.ts \
         apps/daemon/package.json apps/web/app/layout.tsx \
         apps/daemon/src/daemon-paths.ts apps/daemon/src/runtimes/defs/pi.ts; do
    echo "### $f"
    diff -u <(curl -fsSL "$RAW/$OLD/$f") <(curl -fsSL "$RAW/$V/$f") | head -40
done
```

`apps/daemon/src/server.ts` is not in that loop; the checklist below proves its contract
(`STATIC_DIR`, `OD_DATA_DIR`, `PLUGIN_PREVIEWS_ROUTE`, the `/api/*` routes the smoke test
hits).

Run the **interface checklist** against the extracted tag. These are the exact names
`build.sh` and `scripts/smoke-opendesign.sh` depend on; anything it prints is a real break to
fix in Phase 4:

```bash
while read -r file pattern; do
  [ -z "$file" ] && continue
  grep -qF -- "$pattern" "$SRC/$file" || echo "MISSING: $file <- $pattern"
done <<'EOF'
package.json                                  "packageManager": "pnpm@
package.json                                  "node": "~24"
apps/daemon/package.json                      "better-sqlite3"
apps/daemon/package.json                      "node-pty"
apps/daemon/bin/od.mjs                        ../dist/cli.js
apps/daemon/src/daemon-paths.ts               resolveDaemonResourceDir
apps/daemon/src/daemon-paths.ts               resolveDaemonPluginPreviewsDir
apps/daemon/src/daemon-paths.ts               OD_RESOURCE_ROOT
apps/daemon/src/server.ts                     OD_DATA_DIR
apps/daemon/src/server.ts                      'apps', 'web', 'out'
apps/daemon/src/server.ts                     PLUGIN_PREVIEWS_ROUTE
apps/daemon/src/server.ts                     app.get('/api/health'
apps/daemon/src/cli.ts                        OD_PORT
apps/daemon/src/runtimes/defs/pi.ts           --mode
apps/web/app/layout.tsx                       title: 'OpenDesign'
deploy/Dockerfile                             --frozen-lockfile
deploy/Dockerfile                             deploy --legacy --prod
deploy/Dockerfile                             better-sqlite3/deps
tools/pack/src/resources/index.ts             const BUNDLED_RESOURCE_TREES = [
tools/pack/src/resources/index.ts             ] as const;
EOF
# Upstream tree count vs what build.sh installs (the build asserts these are equal):
sed -n '/const BUNDLED_RESOURCE_TREES = \[/,/^] as const;/p' \
  "$SRC/tools/pack/src/resources/index.ts" | grep -c '{ from:'
sed -n '/declare -a RESOURCE_TREES=(/,/^)/p' \
  "$REPO/pixi-recipes/opendesign/build.sh" | grep -cE '^\s+"[^"]+:[^"]+"$'
```

`runtimes/defs/pi.ts` is how OpenDesign runs the agent: it probes with `pi --version` +
`pi --list-models` and drives the conversation with `pi --mode rpc`. If that file changes, read
the diff; the `pi --list-models` line in `.github/workflows/opendesign.yml` and in Phase 5
proves the wiring.

## Phase 3 — edit `recipe.yaml`

`version:` (no prefix), `sha256:`, `pnpm_version:` if it moved, the `nodejs >=X,<Y` range in **both**
`requirements.build` and `requirements.run` if `engines.node` moved, and refresh the commented
`upstream_reported_version:` line. Keep every comment and the field order.

`pixi.lock` does **not** move for a path-recipe pin bump. Only a `pixi.toml` change re-locks,
and then with the pixi version CI pins (`.github/workflows/*.yml`: `v0.81.0`) — a newer local
pixi rewrites the whole lockfile.

## Phase 4 — `build.sh`, only where the interface moved

| upstream name (at the tag)                                                       | what must follow in this recipe                                              |
| -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `BUNDLED_RESOURCE_TREES` `from`→`to` pairs (`tools/pack/src/resources/index.ts`) | the `RESOURCE_TREES` array; the count check fails the build                  |
| `resolveDaemonResourceDir` / `OD_RESOURCE_ROOT` (`daemon-paths.ts`, `server.ts`) | the `resources/<to>` layout                                                  |
| `PROJECT_ROOT` + `STATIC_DIR = <root>/apps/web/out` (`server.ts`)                | the `apps/daemon` + `apps/web/out` copy layout                               |
| `deploy/Dockerfile` cleanup list (`@types`, sqlite `deps`/`src`, test/docs dirs) | the strip block, kept in parity                                              |
| `bin/od.mjs` (`apps/daemon/bin/od.mjs`)                                          | the relative `../opt/opendesign/...` symlink into `${PREFIX}/bin/opendesign` |
| `better-sqlite3`                                                                 | the source rebuild, the `build/Release` trim, the ABI probe                  |
| `node-pty`, `onnxruntime-node` (transitive)                                      | the `prebuilds/` and `bin/napi-v3/` dead-platform trims                      |

A **new** native module means all three of: trim its unloadable platform payload, keep whatever
its loader needs, and extend the ABI probe so the shipped addon is proven under the build's Node.

`scripts/smoke-opendesign.sh` is the acceptance contract: a renamed endpoint (`/api/skills`,
`/api/design-systems`, `/api/design-templates`, `/api/craft`, `/api/prompt-templates`,
`/api/plugins`, `/api/plugin-previews/manifest.json`), a changed `<title>`, or a daemon that
starts writing into `HOME` shows up there. Update the script only for a genuine rename, and say
so in the report.

## Phase 5 — rebuild and smoke

```bash
cd "$REPO"
pixi install -e design                                     # a few minutes cold: install, both builds, node-gyp, deploy
pixi run -e design node --version                          # must print v24.x
pixi run -e design pi --version
pixi run -e design pi --list-models                        # OpenDesign's own model probe
pixi run -e design opendesign-help                         # packaged versions + support boundary
pixi run -e design bash scripts/smoke-opendesign.sh      # needs port 7456 free; OD_SMOKE_PORT=7788 to move
pixi r install-apparmor                                      # once per host, for the sandboxed launcher
pixi run -e design bash scripts/smoke-opendesign-sandbox.sh   # port 7466; OD_SMOKE_SANDBOX_PORT to move
du -sh .pixi/envs/design/opt/opendesign                  # 960 MiB at 0.27.0, ~1 GiB guardrail
```

- `pixi install -e design` **is safe from the bwrap sandbox**, unlike `-e agents`: the host
  `~/.pi` file binds land in the **agents** prefix only.
- The smoke test runs the daemon with `env -i`, an empty `HOME` and a fresh `OD_DATA_DIR`,
  so a pass proves the package is self-sufficient.
- Installed tree must contain **no** build tool: `pnpm`, `node-gyp`, `gcc`, `g++`, `cc`, `make`,
  `python`, `python3` under `.pixi/envs/design/bin` all fail the smoke test.
- If the tree crosses ~1 GiB, the first lever is
  `…/onnxruntime-node/bin/napi-v3/linux/arm64` (34 MiB, unloadable on an x86-64-only package).
  Do not trim licenses/notices or anything under `linux`.
- Native payload trim after install:
  `ls .pixi/envs/design/opt/opendesign/apps/daemon/node_modules/.pnpm/onnxruntime-node@*/node_modules/onnxruntime-node/bin/napi-v3`
  must list `linux` alone.

## Phase 6 — CI and report

`.github/workflows/opendesign.yml` runs the same commands plus **both** smoke tests with
`locked: true`, so CI is the referee: the packaged-tree one, and the sandboxed launcher one
(after `install-apparmor`), which is also where a broken mount order, a missing `--no-git` unset
or a launcher that leaks past Ctrl-C shows up. The job then checks that `opendesign-unsafe`
refuses `--no-git`. After pushing: `gh pr checks --watch` (or `gh run watch <id>`); on a design
failure read the install step first — a lockfile or pixi-version mismatch looks exactly like a
build failure.

```
## OpenDesign updated
- version: 0.27.0 → 0.28.0            (tag open-design-v0.28.0, confirmed in refs/tags; package.json says <marketing version>)
- sha256: <old> → <new>               (computed from the recipe's own URL)
- pnpm_version: <old> → <new> | unchanged   (from the tag's packageManager)
- nodejs range: unchanged | <old> → <new>   (engines.node at the tag)
- RESOURCE_TREES: unchanged (10/10) | <what moved and why>
- interface touch points: all present | MISSING <list> — build.sh changed: no | yes (what)
- build + smoke: pass | fail (<one line>); installed tree <size>
- CI: <run conclusion>
```

When nothing moved, say so explicitly. Finish with `pixi r lint`.

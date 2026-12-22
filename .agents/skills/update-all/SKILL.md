---
name: update-all
description: Update every pinned recipe (llama.cpp source + binary, pi-extensions, herdr, herdr-file-viewer, strata, maya, opendesign), then refresh the lockfile with `pixi update`. Triggered by "update yourself", "update everything", or "do a full update".
compatibility: Requires network access to api.github.com, registry.npmjs.org and herdr.dev. Designed for the pixi-llm-recipes project.
allowed-tools: Bash, Read, Edit, WebFetch
---

Trigger phrases: "update yourself", "update everything", "do a full update", "update all recipes".

## pixi from inside the bwrap sandbox

- **`pixi lock` / `pixi update` are lockfile-only.** They never sync an environment or
  rebuild a local recipe, so they are safe here. `pixi lock` keeps the locked versions;
  `pixi update` bumps to the latest.
- **`pixi install -e agents` (explicit or implicit via `pixi run <task>`) must never run
  in the sandbox — it leaves a half-extracted env.** The workdir bind shadows
  `--ro-bind $CONDA_PREFIX`, so the env sync deletes the old extracted files and only then
  hits the host-mounted `home/.pi/agent/settings.json`, whose unlink fails with **EBUSY**.
  A damaged env shows up as `bin/git` unable to load (`libiconv.so.2: cannot open shared
  object file`) and every plugin's `package.json` gone. Run it from the host, or run the
  underlying script directly.
- **`pixi install -e strata-cuda`, `-e strata-rocm`, `-e maya-cuda`, `-e maya-rocm` and `-e design` are safe**: no host file is
  bind-mounted over those prefixes. (The maya installs compile the engines, so they are the slowest steps; a no-op update
  rebuilds nothing.)

Repair a half-extracted env with `pixi install -e agents` from the host. If a sandbox
install ran anyway, tell the user to run it from the host before launching `pi`/`herdr`
again.

## Phases

Run each sub-skill in order, then report. Skip nothing; report "already at latest" where
nothing moved.

1. **update-llamacpp** — bumps the active `version:` pin in both `llamacpp-source` and
   `llamacpp-binary`; the source follows the newest git tag, the binary the newest tag with
   release assets. Never changes `fork:` or `asset_prefix:`.
2. **update-pi-extensions** — npm pins in the `PLUGINS` list.
3. **update-herdr-file-viewer** — version + two SHA-256 digests.
4. **update-herdr** — stable (Linux) and preview (Windows) pins.
5. **update-strata** — the `version` pin plus the llama.cpp commit its engine builds against,
   then `pixi install -e strata-cuda` and `-e strata-rocm` on ROCm hosts (the engine is compiled, so the pin alone is a
   half-update; ~5-9 min each).
6. **update-maya** — the `version` pin plus the llama.cpp commit and the run requirements its
   recipe carries, then `pixi install -e maya-cuda` and `-e maya-rocm` on ROCm hosts (the engines are compiled, so the pin
   alone is a half-update; no-op updates rebuild nothing). A packaged-engine recipe: a bump does not move
   `pixi.lock`. This is the slow step (~8 min on 32 cores, twice).
7. **update-opendesign** — the `version` tag pin, the source archive `sha256` and the
   `pnpm_version` the tag's lockfile demands, then `pixi install -e design` and the
   empty-environment smoke test. A pin bump does not move `pixi.lock` (path recipe).
8. **`pixi update`** from the project root, to refresh `pixi.lock`.
9. **Report**:

```
## Update Complete

### llama.cpp
- Source: <old> → <new>          (fork pin untouched)
- Binary: <old> → <new>
- Mainline reference: <old> → <new>, or "active = mainline in both; no separate commented pin"
- Binary assets: present at the pinned tag (checked)

### pi-extensions
- Updated: <packages with bumps>   /  Up to date: <rest>

### herdr-file-viewer / herdr
- <old> → <new>, or "already at latest <version>"

### strata
- Version: <old> → <new>        (llama.cpp commit: <old> → <new>)
- Engine rebuilt via `pixi install -e strata-cuda` (and `strata-rocm` on ROCm hosts); smoke test: <health / decode / MTP draft>
- Interface touch points: all present | MISSING <list>
- pack/MTP re-prepared: no | yes (<why>)

### maya
- Version: <old> → <new>        (llama.cpp commit: <old> → <new>)
- Engine rebuilt via `pixi install -e maya-cuda` (and `maya-rocm` on ROCm hosts); compile time: <min:sec>; interface break: none | <what broke>
- restart: not done — user restarts Maya

### opendesign
- Version: <old> → <new>        (pnpm pin: <old> → <new> | unchanged; sha256 refreshed)
- Resource trees: unchanged (10/10) | <what moved>; interface touch points: all present | MISSING <list>
- Rebuilt via `pixi install -e design`; smoke tests (packaged tree + sandboxed launcher): <pass / why it failed>; installed tree <size>

### pixi.lock
- Refreshed via `pixi update`.
```

Finish with `pixi r lint`.

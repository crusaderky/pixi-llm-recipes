---
name: update-llamacpp
description: Update both llamacpp conda recipes (source + binary) to the newest usable release of whatever fork each one pins. The source recipe follows the newest git tag; the binary recipe the newest tag that publishes release assets. Use when asked to bump llamacpp to a newer version.
compatibility: Uses only remote tag and release metadata; no local llama.cpp checkout, `gh` CLI, or token is needed.
allowed-tools: Bash Read Edit
---

## Context

`pixi-recipes/llamacpp-source/recipe.yaml` and `pixi-recipes/llamacpp-binary/recipe.yaml`
each carry several `fork:` / `version:` pairs in their `context:` block, with exactly one
uncommented; the commented ones are reference variants. The source `source:` block
interpolates `${{ fork }}` / `${{ version }}`; the binary recipe also interpolates
`asset_prefix` (`llama` for mainline, `beellama` for beellama). There is no commit-SHA field.

**The active fork tag carries commits the recipe depends on.** Treat each active pin as a
unit: only replace its `version:` with a newer tag from the same fork and the same tag
family. Do not assume a fork tag and a mainline tag with similar names are interchangeable,
and do not infer or describe the fork's patch contents as part of an update.

**Guardrails — violating any item means STOP, not update:**

> ⚠ **Never change `fork:` or `asset_prefix` in this skill.** Switching forks is a separate,
> explicit user request; a version bump only edits `version:` strings. Each recipe may pin
> its own fork; leave both pins as they are.

> ⚠ **The `crusaderky/llama.cpp` fork MUST NOT BE TOUCHED, ever, unless the user explicitly
> asks about it.** This skill never clones, fetches into, checks out, rebases, commits, tags,
> pushes, patches, or otherwise modifies that fork or any local `crusaderky` git tree. Only
> read remote tag and release metadata and edit `version:` in this repo. If the user
> explicitly asks about that fork, stop applying this skill and handle it as a separate
> request.

> ⚠ **No local llama.cpp git tree is part of this skill.** Never fetch, rebase, patch, tag,
> or push a local checkout. Verify tags remotely; edit only the recipes in this repo.

> ⚠ **Use git tags, never branches.** `version:` must be an exact name returned under
> `refs/tags/` by `git ls-remote --tags --refs`. A branch named `v0.4.7` is not a pin.

> ⚠ **Binary pins need release assets, not just a tag.** `pixi-recipes/llamacpp-binary`
> downloads `ASSET_PREFIX-<version>-bin-*` archives from the tag's GitHub release; a tag
> with no release is unusable there even though `git ls-remote` lists it. Compare the
> project-relevant asset sets and apply the decision rules below; ignore assets the project
> does not use and never select a tag using only one expected archive. The source recipe is
> not subject to this check.

> ⚠ **Never change the tag family/series.** Keep the current family when selecting a
> replacement: `beellama-staging-v0.5.0-r3` advances only to another `-rN` of the same
> base; `bNNNN` only to a higher `bNNNN`; `vX.Y.Z` only to another stable semver.

> ⚠ **Never downgrade a recipe relative to its own current pin; compare numerically, not
> lexically.** `r10` > `r9`, `b12613` > `b9999`, `v0.4.10` > `v0.4.9`. A stable `vX.Y.Z`
> wins over either preview spelling for the same numeric version. If no strictly newer
> usable tag exists, keep the pin. The binary pin may legitimately trail the source pin
> because its tag must also publish release assets.

> ⚠ **Verify every current and candidate tag** exists under `refs/tags/` on that exact
> fork. If the current value is not a tag, or a candidate cannot be verified, stop and
> report the ambiguity.

## Phase 1 — fetch latest versions

Use `git ls-remote --tags --refs`, not the GitHub REST API (rate-limited without auth).
Read the active `fork:` from each recipe first:

```bash
# FORK = the exact active fork from recipe.yaml; tags only, no branches.
git ls-remote --tags --refs "https://github.com/${FORK}.git" \
  | awk '$2 ~ /^refs\/tags\// { sub("^refs/tags/", "", $2); print $2 }'

# Mainline build tags, for the commented-out reference pin.
git ls-remote --tags --refs https://github.com/ggml-org/llama.cpp.git \
  | awk '$2 ~ /^refs\/tags\/b[0-9]+$/ { sub("^refs/tags/", "", $2); print $2 }'
```

The tag list is only the candidate pool. For the **binary** recipe, fetch the release
asset-name sets for the current pin and each newer candidate, newest first, then filter
them to the project-relevant CPU, Vulkan, CUDA and ROCm assets described below. Ignore
all other assets when making the selection. `ASSET_PREFIX` comes from that recipe's
active context block (`llama` for mainline, `beellama` for beellama). List the names with,
for example:

```bash
gh api "repos/${FORK}/releases/tags/${tag}" --jq '.assets[].name'
```

Do not select a candidate using only one expected archive. A 404 from
`/releases/tags/<tag>` means that tag has no release at all; skip it. If the API is
rate-limited, use `gh api` when authenticated, or check candidates directly with
`curl -sIL` on the asset URLs. Never fall back to the newest tag with no assets.

Asset postfixes drift between releases (upstream renamed the ROCm archive from
`ubuntu-rocm-7.2-x64` to `ubuntu-rocm-10.0-x64`). Compare only the project-relevant names
in the releases with the postfixes in `build.sh` / `build.bat`. Derive that set from the
scripts, `variants.yaml`, and the recipe's platform `skip` rules. Only CPU, Vulkan, CUDA
and ROCm assets count; ignore every other asset (for example SYCL, Android, macOS,
OpenVINO and other platform-specific payloads), even when it is present or missing. A
renamed or removed relevant archive is an interface break to report and apply the
following decision rules; never silently change the scripts' expectations.

### Binary asset-set decisions

- **Reduced relevant coverage — STOP and ask.** If a newer tag contains most of the current
  project-relevant assets but fewer relevant assets overall, or otherwise loses a relevant
  asset from the current set, do not upgrade. Ask the user what to do and explain which
  current backend/platform archives would disappear and which
  `pixi install -e llamacpp-binary-<backend>` builds would break.
- **At least current relevant coverage — UPGRADE and ask.** If a newer tag contains at least
  every project-relevant asset in the current pin's set, upgrade to the newest such tag even
  when it lacks other relevant assets expected by `build.sh` / `build.bat`. Ask whether to
  remove those missing expectations and explain which backend/platform is likely to break
  because the scripts still request them.
- Any other ambiguous relevant-asset comparison: stop and ask rather than guessing.

Tag families:

- `bNNNN` — mainline llama.cpp build tags.
- `beellama-staging-vMAJOR.MINOR.PATCH-rREV` — staging family; revisions are numeric.
- `vMAJOR.MINOR.PATCH` — stable semver.
- `preview-vMAJOR.MINOR.PATCH` or `vMAJOR.MINOR.PATCH-preview` — preview semver; stable
  wins over both spellings when `vMAJOR.MINOR.PATCH` exists.

The sole allowed cross-family transition is preview → the exact stable tag with the same
numeric version. Reject names that exist only as branches and unrelated tag spellings.

## Phase 2 — active pins

Update **only** `version:` for each recipe's active fork:

1. `bNNNN` → highest `bNNNN` strictly greater than the current number, subject to the binary
   asset check above. The source and binary recipes may therefore land on different numbers;
   leave a valid binary pin alone when only later tag-only releases appeared.
2. `beellama-staging-vX.Y.Z-rN` → highest `rM > rN` in the same staging series. Never
   substitute `vX.Y.Z`, even when numerically newer.
3. Stable `vX.Y.Z` → highest stable `vA.B.C` that is strictly newer.
4. Preview → exact stable `vX.Y.Z` when it exists, else the newest valid preview with a
   strictly higher numeric version.
5. Any other spelling (branch, SHA, unknown pattern) → stop, do not guess.

## Phase 3 — commented mainline reference

If the recipe has a `# fork: ggml-org/llama.cpp` / `# version: bNNNN` pair and that fork
is not the active one, update the commented `bNNNN` to the latest mainline tag, keeping
the `#` prefix. When mainline is already active (the current state), there is no separate
reference pin to bump: say so instead of inventing a duplicate comment.

## Phase 4 — verify and report

### Retesting

When retesting llama.cpp source or binary packages, test the backend for the available
hardware, not CPU by default:

- On NVIDIA hardware, retest the CUDA build. On AMD hardware with the required system
  ROCm installation, retest the ROCm build. A CPU-only source test is not sufficient on a
  GPU host.
- For the binary recipe, use the CUDA or ROCm binary environment matching that hardware.
  If neither CUDA nor ROCm is available, test the CPU binary environment instead.

Checklist before reporting completion:

- [ ] `fork:` and `asset_prefix` unchanged in every context block
- [ ] current and selected `version:` values came from `refs/tags/`, never `refs/heads/`
- [ ] project-relevant binary asset-set comparison is complete, and any required stop/upgrade question and repo-impact explanation are documented
- [ ] selected tag is strictly newer for that recipe; no downgrade or family change
- [ ] every current and candidate tag verified to exist
- [ ] commented mainline reference updated only when separate from the active pin
- [ ] `pixi lock` run and `pixi r lint` clean

Report each recipe's active version and its mainline reference (or "active = mainline"),
including the binary asset check even when the pin did not move. When nothing moved, say so
explicitly.

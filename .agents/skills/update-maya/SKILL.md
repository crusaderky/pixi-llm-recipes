---
name: update-maya
description: Update the maya conda recipe to the latest Project Maya release — bump the `version` pin, re-sync the llama.cpp commit and run requirements from the tagged setup.py, and rebuild the engine only when the version increased. Do not restart Maya; tell the user Maya changed and they should restart it themselves. Use when asked to "update maya" or "bump maya".
compatibility: Requires network access to github.com and conda's CUDA build toolchain for the engine rebuild; no running GPU host or model files are needed. Designed for the pixi-llm-recipes project.
allowed-tools: Bash Read Edit
---

`pixi-recipes/maya/` ships the app tree, the llama.cpp source the engines compile against, and
the engine this project deploys (`maya-hy4`, compiled at package build time). The environment
has no compiler, so a version bump's package build is also the one engine rebuild. Rebuild only
when `version:` actually increased; a no-op update rebuilds nothing. This skill never restarts
Maya: tell the user Maya changed and they should restart it themselves.

## What a bump touches

| pin                | where                                         | new value from                                                         |
| ------------------ | --------------------------------------------- | ---------------------------------------------------------------------- |
| `version`          | `context:` in `pixi-recipes/maya/recipe.yaml` | the release tag, without the `v` (`source:` builds `v${{ version }}`)  |
| `llama_cpp_commit` | same `context:` block                         | `LLAMA_CPP_COMMIT` in that tag's `setup.py`                            |
| `requirements.run` | same `recipe.yaml`                            | `PY_PACKAGES` in that tag's `setup.py` (+ `textual`, the setup screen) |

`build.sh` refuses a tag whose `setup.py` pins another llama.cpp commit, so the two moves are
checked against each other by the build itself.

Model file lists, revisions, sizes and sha256 come from the tagged checkout
(`tools/<family>/download.json`), which `scripts/maya/run.py` reads out of the installed tree
at run time — no edit here. `maya.ini` is a choice of profile, not a pin.

**Guardrails — violating any item means STOP, not update:**

> ⚠ **Tags only, from `refs/tags/`.** Never a branch, never a commit SHA. The candidate must be
> newer than the current pin (never a downgrade).

> ⚠ **Rebuild on a version increase only; leave the restart to the user.** Run the engine
> rebuild (`pixi install -e maya-cuda`, and `maya-rocm` on a host with system ROCm 10) only when the new
> tag is strictly newer than the current pin. Do not run `maya-start`, `maya-restart`, `maya-stop`, `maya-install`, or any chat or
> benchmark request. Report the change and let the user prepare and restart Maya.

> ⚠ **`llama_cpp_commit` is upstream's own value, copied verbatim.** Not a commit of your
> choosing, and not the fork the llamacpp recipes pin.

> ⚠ **A bump changes pins, not code.** Do not touch `build.sh`, `scripts/maya/run.py`,
> `scripts/maya/common.py` or the lifecycle scripts unless the rebuild proves an interface
> break — and report it before rewriting anything. Not `maya.ini` either.

> ⚠ **`pixi.lock` is generated.** Regenerate with `pixi lock`; never hand-edit it.

## Phases

1. **Find the release.** `gh api "repos/mw00/project-maya/tags?per_page=20" --jq '.[].name'`;
   pick the newest `vX.Y.Z` newer than the pin.

2. **Read that tag's pins.**
   `gh api repos/mw00/project-maya/contents/setup.py?ref=vX.Y.Z --jq .content | base64 -d |
   grep -n 'LLAMA_CPP_COMMIT\|PY_PACKAGES'`. Also `git -C /tmp show <tag>:VERSION` if the tag's
   name and `VERSION` disagree (they should not).

3. **Edit `pixi-recipes/maya/recipe.yaml`**: `version`, `llama_cpp_commit`, and `requirements.run`
   if `PY_PACKAGES` grew or shrank. Leave the CUDA pin, the toolchain requirements and the
   `skip` rules alone unless that release says otherwise.

4. **Rebuild the engine (only when the version moved).**
   `pixi lock` → `pixi install -e maya-cuda` (and `maya-rocm` on ROCm hosts). The CUDA build compiles `maya-hy4` for
   `cuda_architectures` and writes `build/MAYA-BUILD.json`; it does not prepare a model or
   touch a running server. An engine build that stops is reported with the compilers' last
   lines: check the recipe's `cuda-nvcc` build requirement, then that `llama_cpp_commit`
   matches. Then run `pixi r -e maya-cuda maya-check` (and `pixi r -e maya-rocm maya-check`
   on ROCm hosts) to verify the compiled engines, their source hash, stamp and dynamic links.
   If nothing moved, skip this step and say so.

5. **No restart, no smoke test.** Do not run `maya-start`, `maya-restart`, `maya-stop`,
   `maya-install`, `llama-benchy-maya`, or any llama-server command. `maya-check` above is a
   build verification, not a model smoke test. Maya's model files, pack, run config and
   server process are the user's to manage. Tell the user: "Maya changed to <version>; the
   engine was rebuilt. I did not restart it — restart Maya yourself when ready."

6. **Finish.** `pixi r lint`, then report the old and new pins, both llama.cpp commits, the
   engine build time, the `maya-check` results, and any interface break found in the build.
   `git diff --stat` must show only `pixi-recipes/maya/recipe.yaml`, `pixi.lock` and — if the
   numbers moved — the README row.

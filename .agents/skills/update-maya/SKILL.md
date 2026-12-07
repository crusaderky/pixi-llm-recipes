---
name: update-maya
description: Update the maya conda recipe to the latest Project Maya release — bump the `version` pin, re-sync the llama.cpp commit its engines build against, refresh the run requirements from the tagged setup.py, reinstall the env, re-prepare a profile and smoke-test the server. Use when asked to "update maya", "bump maya", or "update the Project Maya recipe".
compatibility: Requires network access to github.com and huggingface.co, plus an NVIDIA host with the profile's model files already in ~/.cache. Designed for the pixi-llm-recipes project.
allowed-tools: Bash Read Edit
---

`pixi-recipes/maya/` ships the app tree, the llama.cpp source the engines compile against, and
the engine this project deploys (`maya-hy4`, compiled at package build time). A version bump
therefore moves two pins and costs one package build, which is also the one engine rebuild —
the environment has no compiler, so nothing is ever compiled on the machine that runs it.

## What a bump touches

| pin                | where                                         | new value from                                                         |
| ------------------ | --------------------------------------------- | ---------------------------------------------------------------------- |
| `version`          | `context:` in `pixi-recipes/maya/recipe.yaml` | the release tag, without the `v` (`source:` builds `v${{ version }}`)  |
| `llama_cpp_commit` | same `context:` block                         | `LLAMA_CPP_COMMIT` in that tag's `setup.py`                            |
| `requirements.run` | same `recipe.yaml`                            | `PY_PACKAGES` in that tag's `setup.py` (+ `textual`, the setup screen) |

`build.sh` refuses a tag whose `setup.py` pins another llama.cpp commit, so the two moves are
checked against each other by the build itself.

Nothing else is ours to change: the file lists, revisions, sizes and sha256 of every model come
from the tagged checkout (`tools/hy4/download.json`, `tools/ds4/download.json`,
`tools/mm3/download.json`, `tools/ik2/download.json`), which `scripts/maya/run.py` reads out of
the installed tree at run time. `maya.ini` is a choice of profile, not a pin.

**Guardrails — violating any item means STOP, not update:**

> ⚠ **Tags only, from `refs/tags/`.** Never a branch, never a commit SHA. The candidate must be
> newer than the current pin (never a downgrade).

> ⚠ **`llama_cpp_commit` is upstream's own value, copied verbatim.** Not a commit of your
> choosing, and not the fork the llama-cpp recipes pin.

> ⚠ **A bump changes pins, not code.** Do not touch `build.sh`, `scripts/maya/run.py`,
> `scripts/maya/common.py` or the lifecycle scripts unless the smoke test proves an interface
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

4. **Reinstall and prepare.**
   `pixi lock` → `pixi install -e maya` (no compile yet) →
   `pixi r maya-install <profile>`. The build compiles `maya-hy4` for
   `cuda_architectures` and writes `build/MAYA-BUILD.json`; `maya-install` then links the model
   files out of the cache again, re-verifies them and rebuilds the pack in the new tree. An
   engine build that stops is reported with the compilers' last lines: check the recipe's
   `cuda-nvcc` build requirement, then that `llama_cpp_commit` matches.

5. **Smoke-test.**
   `pixi r maya-start <profile>` → `/v1/models` lists the profile's model with `"loaded"` and
   `meta.n_ctx`; `/health` shows the same `version` as the recipe; one
   `POST /v1/chat/completions` answers with `reasoning_content`, not an error. Then
   `pixi r llama-benchy-maya` (a couple of minutes) to confirm throughput did not collapse, and
   `pixi r maya-stop`.

6. **Cross-check the llama.cpp entry.** `models.ini`'s `[Hy4-Flash]` names the same GGUF
   (`hf = peasantsmith/Hy4-Flash-Maya-GGUF:Maya-S`, which resolves to the blobs Maya already
   cached): `pixi run -e llamacpp-source-cuda llamacpp-start` +
   `pixi r llama-benchy --model Hy4-Flash` proves it. If upstream llama.cpp now accepts the
   unscaled `per_layer_token_embd.weight` (see AGENTS.md), the binary envs work too — re-measure
   and update the README note.

7. **Finish.** `pixi r lint`, then report: the old and new pins, both llama.cpp commits, the
   engine build time, the smoke-test evidence, and the new throughput next to the old one.
   `git diff --stat` must show only `pixi-recipes/maya/recipe.yaml`, `pixi.lock` and — if the
   numbers moved — the README row.

---
name: update-strata
description: Update the strata conda recipe to the latest Strata release — bump the `version` pin, re-sync the llama.cpp commit and run requirements from the tagged setup.py, rebuild the engine only when the version increased, and leave restart to the user. Use when asked to "update strata" or "bump strata".
compatibility: Requires network access to github.com (git ls-remote, gh api) and conda's CUDA 13.1 toolchain for the engine rebuild; no running GPU host or prepared model files are needed. Designed for the pixi-llm-recipes project.
allowed-tools: Bash Read Edit
---

`pixi-recipes/strata/` packages the Strata app tree **and** compiles its C++/CUDA engine: a
version increase rebuilds the engine for that tag, and the vendored llama.cpp commit moves with
it. A no-op update rebuilds nothing. This skill never restarts Strata: tell the user Strata
changed and they should restart it themselves.

## What a bump touches

| pin                  | where                                           | new value from                                                        |
| -------------------- | ----------------------------------------------- | --------------------------------------------------------------------- |
| `version`            | `context:` in `pixi-recipes/strata/recipe.yaml` | the release tag, without the `v` (`source:` builds `v${{ version }}`) |
| `llama_cpp_commit`   | same `context:` block                           | `LLAMA_CPP_COMMIT` in that tag's `setup.py`                           |
| `requirements.run`   | same `recipe.yaml`                              | `PY_PACKAGES` + `requirements.txt` of that tag's `setup.py`           |
| `cuda_architectures` | same `context:` block                           | **never** (`86` = RTX 30 series)                                      |

Hugging Face pins are **not** ours: `HF_REVISIONS` (`setup.py`) and `PINNED_REVISION`
(`tools/mtp_fetch.py`) live upstream and `scripts/strata/run.py` reads them out of the installed
`setup.py` at run time. The first start after such a bump re-fetches that revision's files into
`~/.cache/huggingface/hub`.

**Guardrails — violating any item means STOP, not update:**

> ⚠ **Tags only, from `refs/tags/`.** Never a branch, never a commit SHA, never a tag guessed from
> a release title. The candidate must be strictly newer than the current pin, and
> `prerelease`/`draft` releases are skipped unless the current pin is itself one.

> ⚠ **Rebuild on a version increase only; leave the restart to the user.** Run the engine
> rebuild (`pixi install -e strata-cuda`, and `strata-rocm` on a host with system ROCm 10) only when the new
> tag is strictly newer than the current pin. Do not run `strata-install`, `strata-start`, `strata-stop`, `strata-restart`, or any
> request against a live server. Report the change and let the user prepare and restart Strata.

> ⚠ **`llama_cpp_commit` is upstream's own value, copied verbatim.** Not a commit of your
> choosing, not the fork the llamacpp recipes pin. The engine links that ggml and the runtime
> tools (`iq_pack.py`, `pack_index.py`, the tokenizer builder) read GGUFs through that commit's
> `gguf-py`.

> ⚠ **A version bump changes pins, not code.** Do not touch `build.sh`, `scripts/strata/run.py`,
> `scripts/strata/common.py` or the lifecycle scripts unless Phase 5 reports a real interface
> break — and if it does, report it before rewriting anything. Not `strata.ini` either: which
> model this machine serves, at what context and what VRAM reserve, is the owner's choice.

## Phase 1 — the target version

```bash
git ls-remote --tags --refs https://github.com/Niko1221/Strata.git \
  | awk '{sub("^refs/tags/", "", $2); print $2}' | sort -V | tail -8
gh api repos/Niko1221/Strata/releases --jq '.[0:6] | .[] | "\(.tag_name) prerelease=\(.prerelease) \(.published_at)"'
```

Read the release bodies of **every** version between the current pin and the target: that is
where a pack-format change ("re-prepare"), a new engine argument or a new `.venv` requirement
is announced, and the handoff needs that answer.

## Phase 2 — read the new tag

```bash
V=v0.1.40   # the validated tag
gh api "repos/Niko1221/Strata/contents/setup.py?ref=$V" --jq .content | base64 -d > /tmp/strata-setup.py
gh api "repos/Niko1221/Strata/contents/requirements.txt?ref=$V" --jq .content | base64 -d > /tmp/strata-req.txt
grep -n "LLAMA_CPP_COMMIT\|^PY_PACKAGES" /tmp/strata-setup.py; cat /tmp/strata-req.txt
```

Diff the package names against the recipe's `requirements.run`. If a name is missing there, add
it — these are the packages `scripts/strata/run.py` checks for instead of letting setup.py pip
into the prefix. Requirements carrying a marker that does not apply on Linux (e.g.
`colorama; sys_platform == "win32"`) need **no** conda counterpart: the wrapper evaluates markers
before checking.

The list the wrapper checks is `runtime_packages()`: `requirements.txt` **plus**
`requirements-monitor.txt` when that file is in the app tree. A bump also asks which
requirements files exist, and `build.sh`'s copy list must carry all of them — a file that is not
installed is silently skipped by `exists()` instead of checked. 0.2.9's three:
`requirements.txt`, `requirements-monitor.txt`, `requirements-build.txt` (cmake/ninja, which
stay in the recipe's run list so `ensure_build_tools()` finds the binaries).

Also diff the app tree `build.sh` copies against what `setup.py` and `serve/server.py` import at
module level. Both import the stdlib-only `strata_control/` package, so an app tree without it
cannot even be loaded: `pixi install -e strata-cuda` succeeds, `import setup` does not, and every
start fails. That is a Phase 3 edit to `build.sh`, not a pin.

## Phase 3 — edit the recipe

`version:` (no `v`), `llama_cpp_commit:`, and the `run:` list if it changed. Leave `build.number`
at `0`, and leave the `skip:` list, `dynamic_linking`, and the CUDA requirements alone.

## Phase 4 — rebuild the engine only

Run the rebuild only when `version:` actually increased:

```bash
pixi lock
pixi install -e strata-cuda         # ~5-9 min: compiles the engine + image encoder for the new sources
# and, on a host with system ROCm 10:
pixi install -e strata-rocm
```

After the rebuild, verify each rebuilt environment with `pixi r -e strata-cuda strata-check`
(and `pixi r -e strata-rocm strata-check` on ROCm hosts): it checks the main engine, vision
readers, Qwen4 `q4_lite` shape engine component, source hashes, stamps and dynamic links. A
failing check is a real build/interface break to report.

If nothing moved, skip the rebuild and say so. `pixi install -e strata-cuda` (and `strata-rocm` on ROCm hosts) **is safe
from the bwrap sandbox**, unlike `-e agents`: no host file is bind-mounted over the strata prefix. The
compile is the slow part; it does not touch the pack, the model, or the running server.

Do not run `strata-install`, `strata-start`, `strata-restart`, `strata-stop`, or any request
against a live server. The pack (`~/.cache/strata-data/packs/<tag>`), MTP layer
(`~/.cache/strata-data/mtp/rt`), run config and server process stay as they are. If the release
notes announce a pack or `rt` format change, put that in the handoff instead of deleting caches
here.

## Phase 5 — interface checklist

`build.sh` and `scripts/strata/run.py` call into upstream's `setup.py` and tools **by name**.
After `pixi install -e strata-cuda` (and `strata-rocm`), anything printed below is a real break:

```bash
APP=.pixi/envs/strata-cuda/opt/strata/terminal
while read -r file pattern; do
  grep -q -- "$pattern" "$APP/$file" 2>/dev/null || echo "MISSING: $file <- $pattern"
done <<'EOF'
setup.py find_nvcc
setup.py cmake_build
setup.py def host_compiler_defs
setup.py def ggml_defs
setup.py def engine_defs
setup.py def vision_llama
setup.py ENGINE_SOURCES
setup.py VISION_SOURCES
setup.py source_version
setup.py source_hash
setup.py LLAMA_CPP_COMMIT
setup.py def pip_install
setup.py def req_name
setup.py def _installed
setup.py ^FAMILIES
setup.py ^MODELS
setup.py def model_file
setup.py def model_shards
setup.py def model_hf
setup.py STRATA_EXECV
setup.py "--gguf-dir"
setup.py "--no-start"
setup.py "--data-dir"
setup.py "--draft-vocab"
setup.py "--no-browser"
setup.py "--yes"
setup.py def install_build_tools
CMakeLists.txt STRATA_ENABLE_CUDA
tools/vision/CMakeLists.txt STRATA_VISION_CUDA
tools/mtp_fetch.py def verify
tools/mtp_pack.py --experts
tools/mtp_rt.py --gguf
serve/server.py "loaded": self.loaded()
EOF
for d in serve tools data src include cmake strata_control engine third_party/ggml \
    third_party/strata-ggml third_party/strata-llama third_party/llama.cpp/gguf-py; do
  [ -e "$APP/$d" ] || echo "MISSING: $d/"
done
# the two Python entry points that must load the tree, not just the flags in it
python -c "import sys; sys.path.insert(0, '$APP'); import setup, serve.server" || echo "MISSING: import"
# the first start must find the engine current, or it offers to compile it (see AGENTS.md)
python - "$APP" <<'EOF'
import json, sys; sys.path.insert(0, sys.argv[1]); import setup
meta = json.load(open(sys.argv[1] + "/engine/BUILD.json"))
assert meta["src"] == setup.source_hash(setup.ENGINE_SOURCES), "engine src hash drifted"
assert meta["vision_src"] == setup.source_hash(setup.VISION_SOURCES), "vision hash drifted"
print("engine current:", meta["version"])
EOF
```

`engine/strata` and `engine/strata-vision` must exist and be executable; `scripts/strata/run.py`
depends on setup.py's `EXE`/`VEXE` names matching what `build.sh` copied. The Qwen4 `q4_lite`
shape engine component must be installed under
`.pixi/envs/strata-<backend>/.local/share/strata/components/shapes/q4_lite/engine/` with a
valid `engine-component.json`, `strata --geometry` printing `q4_lite`, and its `strata-vision`
reader (the recipe builds it for CUDA and ROCm; `strata-check` verifies it). `engine/strata
--version` prints the engine package number, which is not the app version.

`engine/libstrata_kq.so` is **not** expected: since 0.2.14 the CUDA prompt path runs on Strata's
own fused kernels, `STRATA_MMQ` defaults OFF, and `strata_kq` is built only inside the MMQ branch.
Check the engine log says `prompt kernels: … on the fused kernels` instead of chasing the file.

## Phase 6 — report

```
## Strata updated
- version: 0.1.39 → 0.1.40          (tag v0.1.40, confirmed in refs/tags)
- llama_cpp_commit: <old> → <new>   (from the tag's setup.py LLAMA_CPP_COMMIT)
- requirements.run: <added, or "unchanged">
- engine rebuilt for sm_86; STRATA_CUDA_ARCHITECTURES untouched
- strata-check: passed for cuda (and rocm) | failed <detail>
- interface touch points: all present | MISSING <list>
- restart: not done — user restarts Strata
- handoff: "Strata changed to <version>; the engine was rebuilt. I did not restart it — restart Strata yourself when ready."
```

When nothing moved, say so explicitly, skip the rebuild, and report that no restart was needed.
Finish with `pixi r lint`.

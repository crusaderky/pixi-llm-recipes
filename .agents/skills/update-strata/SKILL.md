---
name: update-strata
description: Update the strata conda recipe to the latest Strata release — bump the `version` pin, re-sync the llama.cpp commit its engine builds against, refresh the run requirements from the tagged setup.py, rebuild the env and smoke-test the server. Use when asked to "update strata", "bump strata", or "update the strata recipe".
compatibility: Requires network access to github.com (git ls-remote, gh api) and an NVIDIA host with conda's CUDA 13.1 for the rebuild. Designed for the pixi-llm-recipes project.
allowed-tools: Bash Read Edit
---

`pixi-recipes/strata/` packages the Strata app tree **and** compiles its C++/CUDA engine, so a
version bump is not just a string: the engine is rebuilt for that tag, and the llama.cpp commit
the recipe vendors must move with it.

## What a bump touches

| pin                  | where                                           | new value from                                                        |
| -------------------- | ----------------------------------------------- | --------------------------------------------------------------------- |
| `version`            | `context:` in `pixi-recipes/strata/recipe.yaml` | the release tag, without the `v` (`source:` builds `v${{ version }}`) |
| `llama_cpp_commit`   | same `context:` block                           | `LLAMA_CPP_COMMIT` in that tag's `setup.py`                           |
| `requirements.run`   | same `recipe.yaml`                              | `PY_PACKAGES` + `requirements.txt` of that tag's `setup.py`           |
| `cuda_architectures` | same `context:` block                           | **never** (`86` = RTX 30 series)                                      |

Hugging Face pins are **not** ours: `HF_REVISIONS` (`setup.py`) and `PINNED_REVISION`
(`tools/mtp_fetch.py`) live upstream and `scripts/strata/run.py` reads them out of the installed
`setup.py` at run time, so a revision bump needs no edit here. It does mean the first start after
such a bump fetches that revision's files into `~/.cache/huggingface/hub` again (the old
revision's blobs stay until `hf cache delete`).

**Guardrails — violating any item means STOP, not update:**

> ⚠ **Tags only, from `refs/tags/`.** Never a branch, never a commit SHA, never a tag guessed from
> a release title. The candidate must be strictly newer than the current pin (never a downgrade),
> and `prerelease`/`draft` releases are skipped unless the current pin is itself one.

> ⚠ **`llama_cpp_commit` is upstream's own value, copied verbatim.** Not a commit of your
> choosing, not the fork the llama-cpp recipes pin. The engine links that ggml and the runtime
> tools (`iq_pack.py`, `pack_index.py`, the tokenizer builder) read GGUFs through that commit's
> `gguf-py`.

> ⚠ **A version bump changes pins, not code.** Do not touch `build.sh`, `scripts/strata/run.py`,
> `scripts/strata/common.py` or the lifecycle scripts unless Phase 5 reports a real interface
> break — and if it does, report it before rewriting anything. Not `strata.ini` either: which
> model this machine serves, at what context and what VRAM reserve, is the owner's choice and
> lives there.

## Phase 1 — the target version

```bash
git ls-remote --tags --refs https://github.com/Niko1221/Strata.git \
  | awk '{sub("^refs/tags/", "", $2); print $2}' | sort -V | tail -8
gh api repos/Niko1221/Strata/releases --jq '.[0:6] | .[] | "\(.tag_name) prerelease=\(.prerelease) \(.published_at)"'
```

Read the release bodies of **every** version between the current pin and the target — that is
where a pack-format change ("re-prepare"), a new engine argument or a new `.venv` requirement is
announced. Phase 4 needs that answer.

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
before checking, so it never reports them missing.

The list the wrapper checks is `runtime_packages()`: `requirements.txt` **plus**
`requirements-monitor.txt` when that file is in the app tree (0.2: the Terminal's `textual`). So a
bump also asks which requirements files exist, and `build.sh`'s copy list must carry all of them —
a file that is not installed is silently skipped by `exists()` instead of checked. 0.2.9's three:
`requirements.txt`, `requirements-monitor.txt`, `requirements-build.txt` (cmake/ninja, which moved
out of `requirements.txt` there and stay in the recipe's run list so `ensure_build_tools()` finds
the binaries).

Also diff the app tree build.sh copies against what `setup.py` and `serve/server.py` import at
module level. 0.2 moved a lot of code into a `strata_control/` package (stdlib only) and imports it
from both, so an app tree without it cannot even be loaded: `pixi install -e strata` succeeds,
`import setup` does not, and every start fails. That is a Phase 3 edit to `build.sh`, not a pin.

## Phase 3 — edit the recipe

`version:` (no `v`), `llama_cpp_commit:`, and the `run:` list if it changed. Leave `build.number`
at `0`, and leave the `skip:` list, `dynamic_linking`, and the CUDA requirements alone.

## Phase 4 — rebuild and smoke-test

```bash
pixi install -e strata              # ~5-9 min: compiles the engine + image encoder for the new sources
pixi run -e strata strata-install   # re-prepares: re-verifies the model, rewrites the run config
pixi run -e strata strata-start   # ~40 s warm, then /health says "loaded": true
curl -s http://127.0.0.1:8082/health
pixi run -e strata strata-stop
```

(`8082` is what `strata.ini` sets; `pixi run -e strata strata-help` prints the port and every
other parameter the wrapper is about to pass.)

- `pixi install -e strata` **is safe from the bwrap sandbox**, unlike `-e agents`: the strata
  prefix is not the bind-mounted one, so the EBUSY env-sync failure described in `update-all`
  cannot happen. The compile is the slow part; it does not touch the pack or the model.
- Run `strata-install` after a bump even though the model is already prepared: it re-prepares
  whatever `strata.ini` says right now, and the run config
  (`$CONDA_PREFIX/opt/strata/strata-<tag>.json`) is what carries the engine arguments and the
  context size — a plain `strata-start` reuses an existing config untouched unless the
  preparation signature in `<data-dir>/strata-prepared.json` moved. `strata-install`
  is also the cheapest interface test — it exercises the `FAMILIES`/`MODELS`/`--gguf-dir` paths
  in the wrapper (~2 min, no download).
- The pack (`~/.cache/strata-data/packs/<tag>`) and the MTP layer
  (`~/.cache/strata-data/mtp/rt`) carry **no version stamp**; setup.py only checks that their
  files exist. So if the release notes mention a pack or `rt` format change, or the smoke test
  fails, or drafting is dead (`draft_n_accepted: 0`), rebuild both from scratch:

  ```bash
  rm -rf "${HOME}/.cache/strata-data/packs" "${HOME}/.cache/strata-data/mtp"
  pixi run -e strata strata-install   # pack ~2 min; re-fetches the ~5 GB of MTP tensors
  ```

  The re-fetch is expected: `scripts/strata/run.py` trims the MTP build inputs after every successful
  prep (they are ~6 GB and never read again).
- Evidence lives in `strata.log` (repo root, the start/stop messages) and
  `$CONDA_PREFIX/opt/strata/strata-<tag>.log` (the engine's own load log — the `strata mtp: draft
  layer loaded` and `expert cache` lines).

## Phase 5 — interface checklist

An exact pin is not enough: `build.sh` and `scripts/strata/run.py` call into upstream's `setup.py`
and tools **by name**. After `pixi install -e strata`, anything printed below is a real break:

```bash
APP=.pixi/envs/strata/opt/strata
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

The engine binaries matter too: `engine/strata` and `engine/strata-vision` must exist and be
executable (Phase 4's smoke test proves they run — `scripts/strata/run.py` also depends on setup.py's
`EXE`/`VEXE` names matching what `build.sh` copied; `engine/strata --version` prints the engine
package number, which is not the app version — 0.2.9 ships the 0.1.55 engine).

`engine/libstrata_kq.so` is **not** expected: since 0.2.14 the CUDA prompt path runs on Strata's
own fused kernels, `STRATA_MMQ` defaults OFF (as upstream's own build passes it for everything but
arm64), and `strata_kq` is built only inside the MMQ branch. Its absence is correct; check the
engine log says `prompt kernels: … on the fused kernels` instead of chasing the file.

## Phase 6 — report

```
## Strata updated
- version: 0.1.39 → 0.1.40          (tag v0.1.40, confirmed in refs/tags)
- llama_cpp_commit: <old> → <new>   (from the tag's setup.py LLAMA_CPP_COMMIT)
- requirements.run: <added, or "unchanged">
- engine rebuilt for sm_86; STRATA_CUDA_ARCHITECTURES untouched
- smoke test: /health "loaded": true, decode <n> tok/s, MTP draft accepted <n>/<n>
- interface touch points: all present | MISSING <list>
- pack/MTP re-prepared: no | yes (why)
```

When nothing moved, say so explicitly: "already at latest — v0.1.40 is a prerelease and the pin
is v0.1.39; no effective change". Finish with `pixi r lint`.

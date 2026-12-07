# AGENTS.md — Project Guide for Coding Agents

## What this project is

A [pixi](https://pixi.sh/) workspace that:

1. Builds and packages llama.cpp as a conda package via **pixi-build / rattler-build**, from source or from upstream release binaries, for cpu, cuda, vulkan and rocm.
2. Packages the tooling around it: the Pi coding agent's plugins and home dir, [herdr](https://herdr.dev) and its file-viewer plugin.
3. Runs Pi in a bubblewrap sandbox against a local llama-server.
4. Benchmarks throughput (`llama-benchy`), long-context recall (`sample-data/context-bench/`) and model/KV-cache quantization quality (`scripts/perplexity*.py`).
5. Inspects GGUF headers to size weights and KV cache without downloading the weights (`scripts/gguf-meta-extract.py`).

## Layout

```text
pixi.toml                    # workspace: features, environments, tasks
pixi.lock                    # generated; never hand-edit
dprint.json lefthook.yml pyproject.toml   # lint config (`pixi r lint`)
models.ini                   # llama-server multi-model preset (--models-preset)
strata.ini                   # Strata's command line
maya.ini                     # Project Maya model profiles
perplexity.yaml              # sample config for scripts/perplexity.py
chat-templates/              # Jinja chat templates referenced from models.ini
perplexity/                  # archived KLD sweep outputs
.agents/skills/              # agent skills
.github/workflows/           # lint.yml, llamacpp.yml, pi.yml, opendesign.yml
sample-data/
  wiki*.raw                  # perplexity/KLD corpora; describe-me.jpg = multimodal smoke test
  context-bench/             # books, answer keys, runner, report aggregator
scripts/
  llamacpp/                # start.sh stop.sh
  strata/                  # start.sh stop.sh restart.sh install.sh help.py run.py
                           # common.py bench.py inject-model.sh
  maya/                    # start.sh stop.sh restart.sh install.sh help.py run.py
                           # common.py bench.py inject-model.sh
  bwrap-pi.sh pi-unsafe.sh run-herdr.sh
  opendesign-bwrap.sh opendesign-unsafe.sh opendesign-help.sh
  smoke-opendesign.sh smoke-opendesign-sandbox.sh
  inject-pi-extensions.sh inject-herdr-file-viewer.sh
  install-bin.sh uninstall-bin.sh install-{apparmor,clipboard,file-viewer-renderers,
    git,memlock,oomd}.sh
  git-guards/                # git/gh PATH wrappers + hook farm
  install/{pi,opendesign,herdr,gh,herdr.desktop,herdr.png}
  gguf_common.py kv_cache_common.py perplexity_common.py   # shared, stdlib-only
  perplexity.py perplexity-report.py gguf-meta-extract.py llama-cpp-changelog.py
pixi-recipes/
  llama-cpp-source/    recipe.yaml variants.yaml build.sh patches/
  llama-cpp-binary/    recipe.yaml variants.yaml build.sh build.bat
  strata/              recipe.yaml build.sh   # app + engine + image encoder
  maya/                recipe.yaml build.sh   # app tree + pinned llama.cpp source
  opendesign/          recipe.yaml build.sh   # daemon + static web UI
  pi-extensions/ pi-home/ herdr/ herdr-file-viewer/
```

## Features & Environments (`pixi.toml`)

| Feature                                           | Adds                                                                                    | Tasks                                                                                                                                                                                              |
| ------------------------------------------------- | --------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `llamacpp`                                        | python + pydantic + pyyaml (sweeper); pairs with one backend feature                    | `llama-help`, `llama-version`, `llama-hello`, `llama-list-devices`, `llamacpp-start`, `perplexity`                                                                                                 |
| `llamacpp-{source,binary}-{cpu,cuda,vulkan,rocm}` | pins `llama-cpp` to one recipe + backend flag                                           | —                                                                                                                                                                                                  |
| `pi`                                              | `pi-coding-agent`, `pi-extensions`, `pi-home`                                           | —                                                                                                                                                                                                  |
| `pi-launcher`                                     | no packages; keeps Pi launchers out of `design`                                         | `pi`, `pi-unsafe`, `pi-export` (Linux)                                                                                                                                                             |
| `sandbox`                                         | `bubblewrap` (Linux only)                                                               | —                                                                                                                                                                                                  |
| `herdr`                                           | `herdr`, `herdr-file-viewer` (linux-64 + win-64)                                        | `herdr`                                                                                                                                                                                            |
| `git`                                             | `git`, `gh`                                                                             | —                                                                                                                                                                                                  |
| `git-launcher`                                    | no packages; keeps Git launchers out of `design`                                        | `git`, `gh`                                                                                                                                                                                        |
| `opendesign`                                      | the `opendesign` recipe (linux-64 only)                                                 | `opendesign`, `opendesign-unsafe`, `opendesign-help`                                                                                                                                               |
| `strata`                                          | the `strata` recipe (linux-64 only) + `huggingface_hub`, `curl`                         | `strata-start`, `strata-stop`, `strata-restart`, `strata-install`, `strata-help`                                                                                                                   |
| `maya`                                            | the `maya` recipe (linux-64 only) + `huggingface_hub`, `curl`                           | `maya-start`, `maya-stop`, `maya-restart`, `maya-install`, `maya-help`                                                                                                                             |
| `pytools`                                         | python 3.14, `llama-benchy`, huggingface_hub, transformers, openai, matplotlib, tomli-w | `llama-benchy`, `llama-benchy-strata`, `llama-benchy-maya`, `hf`, `context-bench`, `aggregate-context-bench`, `perplexity-report`, `llama-cpp-changelog`, `gguf-meta-extract`, `openrouter-models` |
| `lint`                                            | lefthook, ruff, dprint, actionlint, shellcheck, pyflakes, codespell, blacken-docs       | `lint`, `install-git-hooks`, `update-dprint`                                                                                                                                                       |

Environments: eight `llamacpp-{source,binary}-{cpu,cuda,vulkan,rocm}`; `agents` = `pi` +
`pi-launcher` + `sandbox` + `git` + `git-launcher` + `herdr` + `pytools` (no standalone
`herdr` env); `design` = `opendesign` + `pi` + `sandbox` + `git`; `lint`, `strata` and
`maya` are their features alone (`no-default-feature`). `llama-benchy-strata` and
`llama-benchy-maya` live in `pytools` so they do not trigger an engine compile.

Ports: llama-server 9931, Strata 8082 (from `strata.ini`), Maya 8086 (from `maya.ini`). Root tasks present
everywhere: `llamacpp-stop`, `llamacpp-restart`. Linux target tasks: `install-apparmor`, `install-bin`,
`install-clipboard`, `install-file-viewer-renderers`, `install-git`, `install-memlock`,
`install-oomd`, `install` (all seven), `uninstall`.

`-e <env>` is needed only for the `llamacpp` tasks, which exist in all eight
`llamacpp-*` envs. Everything else resolves on its own.

## llama-cpp recipes

Both recipes hold all backends in one recipe: the `backend` matrix in `variants.yaml` is
re-exported as a build flag, which `pixi.toml` selects
(`llama-cpp = { path = "pixi-recipes/llama-cpp-source", flags = ["cuda"] }`). Backend
requirements and the ROCm `dynamic_linking` exemptions are gated with
`if: backend == "…"`; unsupported platforms `skip`. Package name is `llama-cpp`, build
string `${{ backend }}_${{ build_number }}`.

### Fork pinning

Each recipe's `context:` block lists several `fork:` / `version:` pairs, exactly one
uncommented. Both recipes currently pin mainline `ggml-org/llama.cpp` version `b12613`;
beellama (`v0.5.0`, `asset_prefix: beellama`) and the personal patch fork
(`beellama-staging-v0.5.0-r3`) are kept as commented references. The source recipe clones
`${{ fork }}` at tag `${{ version }}`; the binary recipe downloads
`<asset_prefix>-<version>-bin-…` release assets. There is no commit-SHA field.

**Never change `fork:`** without an explicit request; it is a deliberate choice. Version
bumps use the **update-llama-cpp** skill, which keeps tag families intact: `bNNNN` →
newer `bNNNN`, stable `vX.Y.Z` → newer stable, preview → exact stable when it exists.

### Source build

| Backend  | CMake flag                                       | Extra build deps                  |
| -------- | ------------------------------------------------ | --------------------------------- |
| `cpu`    | —                                                | —                                 |
| `cuda`   | `-DGGML_CUDA=ON`, `-DGGML_CUDA_FA_ALL_QUANTS=ON` | `cuda-nvcc`, `cuda-version =13.5` |
| `vulkan` | `-DGGML_VULKAN=ON`                               | `shaderc`                         |
| `rocm`   | `-DGGML_HIP=ON`                                  | **system** ROCm                   |

`LLAMA_OPENSSL` defaults to `ON` upstream, so `libllama-common` / `libllama-server-impl`
link libssl directly and the recipe lists `openssl <4` in `host`. The bound is required:
host deps export their run_exports as run requirements, and openssl 4's
(`>=4.1.1,<5.0a0`) is unsatisfiable next to the `python =3.14` every `llamacpp-*` env
carries for the perplexity sweeper (CPython 3.14 needs `>=3.5.9,<4.0a0`).

`build.sh` installs executables and shared libs into `${PREFIX}/opt/llama` (so `dlopen`
finds backend DLLs), sets `RPATH=$ORIGIN`, enables `GGML_BACKEND_DL`,
`GGML_CPU_ALL_VARIANTS`, `GGML_RPC`, disables tests/examples, symlinks `llama-*` and
`rpc-server` into `${PREFIX}/bin` with relative paths, and compiles through conda's
`ccache`. CUDA architectures default to `native` and are overridable with
`LLAMA_CUDA_ARCHS` (`all` uses ggml's portable list). `recipe.yaml` also exposes
`LLAMA_ROCM_PATH` (default `/opt/rocm/core-10.0`) and `LLAMA_GPU_TARGETS` (default
`gfx1150`).

ccache needs `CCACHE_DIR` / `CCACHE_MAXSIZE` passed from `recipe.yaml` (rattler-build
redirects `HOME`); `build.sh` sets `CCACHE_BASEDIR`, `hash_dir=false` and
`compiler_check=content` so objects survive moving build trees. Sloppiness stays at
`time_macros,pch_defines,locale`: the host prefix is passed as `-isystem` and
`CCACHE_BASEDIR` rewrites its path, so `system_headers` (or the mtime/ctime flags) would
make every `${PREFIX}/include` header — openssl, CUDA, vulkan — look immutable and reuse
objects compiled against a different version of them (`llama-server` then died on an
undefined `OPENSSL_sk_set_cmp_thunks`). Purge the cache with `ccache -C` after touching
that line. Patches: `0003-cmake-suppress-unused-parameter-warnings.patch` (conda CUDA headers
are included with `-I`) and `0004-ui-asset-validation.patch` (the HF UI now ships hashed
SvelteKit chunks; validate by file type).

**ROCm is not fully served by conda.** conda-forge has no hipBLAS/rocBLAS, so the build
uses system ROCm 10 under `/opt/rocm/core-10.0`; `build.sh` derives `HIP_PATH`/`HIPCXX`
from `ROCM_PATH` and never calls `hipconfig -R` (Debian alternatives priority, not a
pin). Device targets come from `LLAMA_GPU_TARGETS`; AMD splits device code per gfx, so
other targets need their `amdrocm-core10.0-<gfx>` package. `${ROCM_PATH}/lib` is appended
to `CMAKE_INSTALL_RPATH` and allowlisted in `build.dynamic_linking`, because ROCm 10's
`libamdhip64.so.7` would otherwise silently bind to Ubuntu's ROCm 7.1 under `/usr`.
Verify with `ldd .pixi/envs/llamacpp-source-rocm/opt/llama/libggml-hip.so`. Neither ROCm
feature sets `HSA_OVERRIDE_GFX_VERSION` any more (ROCm 10 has native gfx1150 kernels);
both set `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` for iGPU hosts.

### Binary build

Copies the matching release asset into `${PREFIX}/opt/llama` and symlinks `llama-*` into
`${PREFIX}/bin`; `FORK`, `VERSION` and `ASSET_PREFIX` come from the recipe context. Binary
envs skip compilation entirely.

The source recipe uses `script.file: build.sh`; the binary recipe uses `file: build`,
which rattler-build resolves to `build.sh` on Linux and `build.bat` on Windows. Naming
`build.sh` directly would run bash on Windows, where the generated `build_env.sh` chokes
on vars like `ProgramFiles(x86)`. On Windows there is no `opt/llama` split or symlinks:
executables and DLLs all go into `%PREFIX%\bin`.

Adding a backend: add it to both `variants.yaml` matrices, add a `case` to `build.sh`,
add gated requirements and `skip` entries in `recipe.yaml`, then add the feature/env in
`pixi.toml`, `pixi lock`, `pixi install -e llamacpp-source-<name>`.

## Other recipes

| Recipe              | What it packages                                                                                                                                                           |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pi-extensions`     | Runs `pi install` for each source in `PLUGINS` into `${PREFIX}/home/.pi/agent`; npm pins carry `npm:`. Bump pins, not the recipe version.                                  |
| `pi-home`           | Copies `skills/`, `AGENTS.md`, `keybindings.json` into `${PREFIX}/home/.pi/agent/`, `web-search.json` one level up, and seeds an empty `agent/bin/`.                       |
| `herdr`             | Prebuilt release binaries: Linux stable (`latest.json`, `v{version_stable}`), Windows preview (`preview.json`). Context pins versions and sha256s.                         |
| `herdr-file-viewer` | Plugin root under `${PREFIX}/home/.config/herdr/plugins/herdr-file-viewer/`: prebuilt binary + manifest/scripts/config from the tagged source, plus portable `entry.json`. |
| `strata`            | Strata app tree plus C++/CUDA engine and image encoder, compiled at install time.                                                                                          |
| `opendesign`        | OpenDesign daemon + static UI, built from the pinned tag with conda Node + pnpm.                                                                                           |

Both `herdr` recipes set `dynamic_linking.binary_relocation: false`: rattler-build's
patchelf pass corrupts the static-pie musl Linux binaries. `inject-herdr-file-viewer.sh`
merges the plugin into `~/.config/herdr/plugins.json` from `run-herdr.sh`, before the
PIXI/CONDA env is stripped. Version bumps for all of these plus `llama-cpp` have skills
in `.agents/skills/`; `update-all` chains them and refreshes the lockfile.

## Strata (`strata` env, `strata.ini`)

[Strata](https://github.com/Niko1221/Strata) runs Qwen3.8-Flash-Next (125B MoE) and
Inkling-2-Mini (26.4B MoE, looped) on one GPU plus system RAM, serving
OpenAI/Anthropic/Responses APIs on `127.0.0.1:<port from strata.ini>` (8082). It refuses a
port someone else owns and distinguishes its own `/health` (carries `"loaded"`) from
llama-server's. Whether it can run alongside llama-server is a VRAM question, not a port
one.

The tasks take one profile argument: a section of `strata.ini` or one of its aliases, matched
case-insensitively. `strata-start` and `strata-restart` require it; `strata-stop` needs no
argument. Several profiles share the one `strata` env.

```bash
pixi install -e strata          # solves + compiles the engine (~8 min on 32 cores, once)
pixi run strata-start QFN       # first start of a profile packs the model (~2 min), then serves
pixi run strata-install QFN     # prepare only that profile, no server
pixi run strata-start Inkling
pixi run strata-install Inkling
pixi run strata-restart qfn     # case-insensitive profile/alias
pixi run strata-stop            # SIGTERM, then SIGKILL
pixi r strata-help QFN          # every setup.py parameter + that profile's value
```

### `strata.ini`

Each `[section]` is a model profile with `aliases = [QFN, ...]`; names and aliases match
case-insensitively. The first section is the default only for scripts that allow no argument
(`strata-install`, `strata-help`, the Pi launcher); `strata-start` and `strata-restart` refuse
to fall back to it. `STRATA_PROFILE` names a profile too (the tasks export it from their
positional argument). Every other key is a Strata `setup.py` argument;
`scripts/strata/run.py` has no defaults for them and refuses to run without the file.
Precedence: command line after `--`, then `STRATA_*` env vars (`STRATA_FAMILY`,
`STRATA_MODEL`, `STRATA_VISION`, `STRATA_CONTEXT`, `STRATA_VRAM_RESERVE_MIB`, `STRATA_PORT`,
`STRATA_DATA`, `STRATA_KEEP_MTP_INPUTS`), then the profile. `key = value`, dashes or
underscores, leading `--` optional; empty value is a flag, `off`/`no`/`false` drops one.
`STRATA_INI` selects another file. `port`, `--port` and `STRATA_PORT` drive both the server
and `scripts/strata/start.sh`'s health check (the script asks `run.py --print port`).

`family` and `model` are read live from setup.py's `FAMILIES`/`MODELS`; a `MODELS` entry
may pin its own Hub `revision` and the `quant` its files actually carry. `OWN_PATH_FAMILIES`
(old name `PREVIEW_FAMILIES`) such as `qwen36` keeps its own engine path and GGUF: no
expert pack, profile or MTP fetch, and `vram-reserve-mib` is applied at prepare as
`--expert-vram`. `nvfp4` (ready-made packs) and `MULTI_FILE_FAMILIES` (`deepseek41`) are not
offered — the wrapper only implements GGUF shards into the Hub cache. `inkling-2-mini` is one
exception: its `.strata` build and Vision shard are downloaded and SHA-256 checked by
setup.py into `<data-dir>/models/inkling-2-mini/`; its DSpark drafter is part of the build, so
the profile's `drafter = dspark` only pins the run config's `drafting` key (setup.py's
`--drafter` does not accept it). `hy4-flash` is the other native family: the wrapper lets
setup.py download its build, shared Engram and Vision shard into
`<data-dir>/models/hy4-flash/`, fetch its own `hy4` shape engine and write `drafting: dfly2`;
no `--gguf-dir` is passed. Both families' files and shape engines are watched on start, so
deleting one re-prepares it.
Inkling's KV dtype is FP16 (`--kv auto` means FP16 here, FP8 at
16+ parallel slots, not Flash-Next's int8 default), with automatic host offload at long
contexts (`--kv-offload auto`). The wrapper pins Inkling's `--kv` (from the profile or the
command line) into the config; setup.py ignores the flag on that path, so changing it does
not re-prepare. Qwen's setup has no `--kv auto`: it writes `--kv int8` above 8K context, and
its own "auto" is `--kv-streaming auto` (placement: what stays in VRAM vs host RAM,
recorded as `--kv-resident N` in the config). Inkling's `--kv-offload` is pinned like `--kv`. At 262144 context the engine splits the KV
between VRAM and mapped host RAM at load (`Auto Host KV Offload ... max_ctx=262144`) and a
full 262K-token request completes; at 131072 it instead grows KV elastically during prefill
and OOMs around 90K tokens on a 24 GiB card with the profile's 2048 MiB reserve, so
`--kv-offload on` is needed there (all global KV in host RAM: 4 GiB at fp16, 2 GiB at
fp8/k8v8, decode ~1–2 tok/s). Neither engine streams KV to disk. The two host-KV paths
are not equivalent: QFN's `engine/src/kernels/cuda/kv_stream.cu` resolves misses and copies
KV blocks into a VRAM pool (`--kv-resident`), while Inkling's `ink_attn.cuh` reads mapped
pinned host pointers directly from the attention kernel (`cudaHostAllocMapped` +
`cudaHostGetDevicePointer`), so full-context decode is PCIe-bound (~130K host tokens × 8
global visits ≈ 4 GiB per generated token). DSpark losing its VRAM near 245K is secondary:
forcing all KV to host keeps DSpark alive yet decode falls to ~0.5 tok/s.

A start applies run-config engine arguments verbatim, so a flag read only while preparing
does nothing there. Preparation keys are recorded per model in
`<data-dir>/prepared/<tag>.json` (the old single `strata-prepared.json` is read as a
fallback); changing one triggers one re-prepare (`~2 min`, no download) on the next start,
and `strata-install <profile>` re-prepares only that profile. The wrapper hides all other
run configs from setup.py's start path, so the newest config in the env is irrelevant.
`--context` is the exception: it rewrites `--max-context` in the run config before every
start. A pruned Hub cache makes
the recorded `--gguf-dir` links dangle (vision then dies with `failed to open GGUF
file`); the wrapper stats the folder and forces a re-link. `setup`, `no-start`,
`update`, `check`, `calibrate` and `gguf-dir` are refused in the file — pass one-shot
commands after `--`.

The VRAM reserve is a pin (`vram-reserve-mib = 2048`): the engine's 700 MiB default lets
the expert cache evict the desktop and kill X. On a 3090 with `UD-IQ3_XXS` and
`drafter = dflash2`, the engine logs ~59–60 tok/s decode and ~1500 tok/s cold prefill;
serve's `prompt … (R tok/s)` divides by total prompt tokens, not newly read ones.
Ubuntu also ships `user@.service` as a `systemd-oomd` kill candidate; the recorded victim
was `systemd --user`, taking the whole session down. `scripts/install-oomd.sh` writes a
drop-in setting `ManagedOOMMemoryPressure=auto` for that unit. Starting from inside the
Pi sandbox unshares cgroups, so the engine cannot determine its RAM budget and streams
experts from the page cache instead of RAM — correct answers, lower speed; start from
the host when that matters. On the same 3090, Inkling-2-Mini SQ-15 at 256K with vision
and DSpark measured ~1,350 tok/s prefill (8K fresh prompt) and ~86 tok/s decode (128 output
tokens), from the engine's `timings` in the API answer.

| What                                                             | Where                                                                    |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------ |
| app + run configs (in `terminal/`), built engine + image encoder | `$CONDA_PREFIX/opt/strata/terminal`                                      |
| engine sources hashed into `BUILD.json`                          | `$CONDA_PREFIX/opt/strata/engine`                                        |
| expert pack, MTP layer                                           | `~/.cache/strata-data`                                                   |
| settings                                                         | `$CONDA_PREFIX/.config/strata`                                           |
| engine components, runtime records                               | `$CONDA_PREFIX/.local/share/strata`, `$CONDA_PREFIX/.local/state/strata` |
| model GGUF shards                                                | `~/.cache/huggingface/hub` (same blobs as `llama-server -hf`)            |
| Inkling `.strata` builds                                         | `~/.cache/strata-data/models/inkling-2-mini`                             |
| symlink folder passed as `--gguf-dir`                            | `$CONDA_PREFIX/strata-models/<tag>`                                      |
| last prepared signature of each model                            | `~/.cache/strata-data/prepared/<tag>.json`                               |
| server output                                                    | `strata.log` in the invoking directory                                   |

`scripts/strata/run.py` redirects `XDG_CONFIG_HOME`, `XDG_DATA_HOME` and `XDG_STATE_HOME` under the
prefix; older runs may have left component/state files in `~/.local/share/strata` and
`~/.local/state/strata`. A family whose shape engine is missing from the prefixed component
folder is re-prepared on the next start.

Strata publishes no Linux prebuilt, so the recipe runs upstream `setup.py`'s own
`cmake_build` plus its definition helpers (`host_compiler_defs`, `engine_defs`), excluding
`toolkit_root_defs` and `isa_floor_defs` (`ggml_defs`/`vision_llama` no longer exist since
0.2.16), and writes `terminal/engine/BUILD.json`. The engine is Strata's own fused-kernel code;
confirm from `strata.log` (`prompt kernels: … on the fused kernels`), not the file list.
`llama_cpp_commit` in `pixi-recipes/strata/recipe.yaml` must match setup.py's
`LLAMA_CPP_COMMIT`.

Everything in `ENGINE_SOURCES` (`CMakeLists.txt`, `cmake`, `src`, `include`,
`third_party/ggml`, `third_party/strata-ggml`; plus `terminal/tools/vision` and
`engine/third_party/stb` for `VISION_SOURCES`) must be installed byte for byte, or setup.py
recomputes a stale hash and asks to compile with sudo. `scripts/strata/run.py` replaces
`install_build_tools` with a clear error. `strata_control/` is never compiled but imported
at module level by both setup.py and the server, so it must be installed too.
`cuda_architectures` defaults to `86`; override with `STRATA_CUDA_ARCHITECTURES`.

`scripts/strata/run.py` loads setup.py as a module and replaces: dependency installation
(CUDA libs come from conda, `${PREFIX}/lib` in `BUILD.json`), model download (Hub cache

- symlink folder instead of a second copy), and engine compilation. The MTP layer is
  fetched as byte ranges from the BF16 checkpoint into `~/.cache/strata-data/mtp`;
  only `rt/` is loaded, and the ~5 GB tensors plus intermediate GGUF are deleted after the
  build unless `--keep-mtp-inputs`. DFlash2 is fetched by `scripts/strata/run.py` itself; GGUF-published
  MTP heads are llama.cpp sidecars, not Strata's `rt/` format.

Three settings are applied directly to the run config: `context` (`--max-context`),
`drafter` (the `drafting` key; `dflash2` must be named to survive one-slot starts) and
`vram-reserve-mib`. Other changed keys re-prepare. Sampling comes from the model card's
`MODEL_CARD_SAMPLING` as of Strata 0.1.45; request fields and Chat settings win, and
`strata.ini` sets none. Generated run configs/log files live next to setup.py in
`terminal/` and survive a relink but not a recreated env prefix.

## Project Maya (`maya` env, `maya.ini`)

[Project Maya](https://github.com/mw00/project-maya) runs GLM-5.3(-Flash), DeepSeek-V4.1-Flash,
MiniMax-M3.1-Flash, Hy4-Flash, Inkling 2, Ling-3.2-air and Qwen4-35B-A3B on one consumer GPU
plus RAM and an SSD, serving OpenAI/Anthropic/Responses APIs on
`127.0.0.1:<port from maya.ini>` (8086). Same shape as Strata — profiles in a root ini file,
one model at a time, files in the shared HF cache — with one structural difference: **every
model family has its own C++/CUDA engine** (`maya`, `maya-ds4`, `maya-mm3`, `maya-hy4`,
`maya-ik2`, `maya-ling`, `maya-qwen4moe`), and Maya's own `setup.py` compiles the one you
start, against a llama.cpp commit it pins (`LLAMA_CPP_COMMIT`, currently
`3cf03257f219afbe7334045ff7c6a06ac68c627d` — the commit the strata recipe already pins).

**The recipe compiles the one engine it deploys, and the environment has no compiler.**
`pixi-recipes/maya/` installs the app tree verbatim to `$PREFIX/opt/maya`, that llama.cpp
source under `opt/maya/third_party/llama.cpp`, and `build/maya-hy4` — built with Maya's own
CMake flags (`-DMAYA_ENABLE_CUDA=ON`, `-DMAYA_NATIVE_EXPERTS=ON`,
`-DMAYA_GGML_DIR=<the vendored llama.cpp>`, `-DCUDAToolkit_ROOT=$PREFIX`) for
`cuda_architectures` (context var, `MAYA_CUDA_ARCHITECTURES` env override, default `86`).
`build.sh` writes Maya's own stamp, `build/MAYA-BUILD.json`: `src` = `setup.source_hash(
ENGINE_SOURCES)`, `archs`, `targets: ["maya-hy4"]`, `lib_dirs` (`$PREFIX/lib64`,
`targets/x86_64-linux/lib`, `$PREFIX/lib` — rattler-build rewrites the build prefix in that
file). Object files are dropped: without a compiler they are dead weight. `run:` carries the
CUDA _runtime_ only (`cuda-cudart`, `libcublas`, `libcurand`), no `cuda-nvcc`, no
`gxx_linux-64`, no `cmake`/`ninja`. CUDA is the only backend packaged; the recipe skips
aarch64.

That single decision cascades, and these are the load-bearing bits of `scripts/maya/run.py`:

- **Preparation is in-process, with three steps replaced.** Upstream's `maya.py --setup`
  refuses to run without nvcc and g++, so `maya-install` imports the installed `maya.py` as a
  module and swaps exactly what the package already did: `check_pc` (the GPU questions stay;
  the toolkit/compiler ones cannot be answered and are not asked),
  `tools_step` (no pip install — the env pins the packages — and the vendored llama.cpp
  instead of a download) and `build_step` (no compile; it verifies `MAYA-BUILD.json`'s `src`
  against the tree's source hash and the binary's presence, and `die`s on a mismatch). Then it
  calls Maya's own `main()` with the profile's arguments plus `--setup --no-start`, so the GPU
  choice, the VRAM fit, the drafting decision, the pack (`tools/hy4/pack_gguf.py`, pure
  Python) and the run config are all upstream's. A start of an installed config needs none of
  it: `refresh_engine` is a no-op while the source hash matches, so the recipe is never
  bypassed silently. Adding a second family means compiling its target in `build.sh`
  (`maya-ds4`, `maya-mm3`, …) and allowing it in the wrapper's `build_step`.
- **No private Python environment.** `maya.py` re-executes itself through `maya.sh` when
  `sys.prefix == sys.base_prefix`, which conda satisfies, and `maya.sh` would build a `.venv`
  and pip-install Maya's dependencies unpinned. `MAYA_SH=1` — the marker `maya.sh` sets itself
  — says the interpreter is already the right one, so the pixi packages are used and nothing is
  installed.
- **Files from the shared cache, symlinked into the environment.** For a family whose files
  Maya publishes as a JSON manifest (`tools/hy4/download.json` today) the wrapper fetches them
  at the pinned revision with `huggingface_hub` into `~/.cache/huggingface/hub` — the same
  blobs `llama-server -hf` downloads — and symlinks them (relative targets), flattened and
  under the names the manifest expects, into `$PREFIX/opt/maya/models/<size>/`, then hands
  Maya's setup `--model-dir`. That folder is in the environment because nothing in it is a
  download: the bytes stay in `~/.cache` and the pack Maya writes beside the links is derived
  data, regenerated by `maya-install` after a `pixi clean` with no network. `MAYA_MODELS_DIR`
  moves it; Maya's own default (`<app tree>/Maya-data/models`) is the same place. Other
  families keep Maya's own downloader, pointed at that folder with `--models-dir`.
- **Prepare vs start.** A profile whose run config exists and whose settings did not move is
  started with `--config`; anything else is prepared first. The prepared signature (which
  includes the model folder) is recorded per model in `$PREFIX/opt/maya/prepared/<model>.json`.
  `port`, `host`, `api-key`, `gpus` are start-time (`START_FLAGS`); everything else re-prepares.
  `--force-setup` ignores the record, `--no-prepare` refuses to prepare.
- **`--model-dir` is a preparation flag, never a start one.** `maya.py`'s `choose_family()`
  reads a `--model-dir` with no family flag as "DeepSeek's files": passing it alongside
  `--config` makes a Hy4-Flash start walk into the `maya-ds4` setup. The wrapper adds it only
  to the prepare call.
- **The engine flags maya.py has no option for are written into the config.** `--kv`,
  `--kv-streaming` and `--kv-resident` live in the run config's `args`, and Maya's setup
  rewrites those from what it works out (its Hy4 keep list is `--tp`, `--main-gpu`,
  `--cpu-threads`, `--profile`, `--draft`, `--draft-floor`, plus `--chunk`, `--reserve-gb`,
  `--vram-experts` in the standard layout — never `--kv`), so a value written there by hand is
  lost at the next prepare. `scripts/maya/run.py` writes them in after every prepare, from the profile
  (`kv = q8`), which is why `CONFIG_FLAGS` are in the prepare signature even though maya.py
  never sees them: dropping one from `maya.ini` has to drop it from the config too.
- **No browser.** `maya.py` appends `--open` to its `serve/server.py` command whenever it finds
  a display, and a start from a task is a background service. `scripts/maya/run.py` drops `DISPLAY` and
  `WAYLAND_DISPLAY` from the environment the start inherits, so nothing opens a tab; the
  dashboard is served either way (`"web_ui": false` would take the page away as well).

### `maya.ini`

Sections are profiles; `aliases` are names; selection and precedence are Strata's
(precedence: command line after `--`, then `MAYA_*` env, then the profile; `MAYA_PROFILE`
selects, `MAYA_INI` relocates the file). `maya-start`/`maya-restart` require a profile,
`maya-install`/`maya-help` and the Pi launcher fall back to the first section. Keys are
`maya.py` flags (`model`, `context`, `port`, `gpus`, `drafting`, `vram-reserve-mib`,
`no-vision`, ...) — plus `kv`, `kv-streaming` and `kv-resident`, which are the engine's own
options and go into the run config's `args` instead (`CONFIG_FLAGS`); one-shot commands
(`--setup`, `--no-start`, `--bench`, `--check`, ...) and the flags the wrapper sets itself
(`--backend`, `--model-dir`, `--models-dir`, `--llama-dir`, `--yes`, `--plain`) are refused in
the file with an explanation.

The one shipped profile is **Hy4-Flash · Maya-S**: `model = hy4-flash-maya-s`,
`context = 262144`, `port = 8086`, `gpus = 0`, `drafting = dfly2`, `kv = q8`,
`vram-reserve-mib = 2048`. Hy4's attention is a latent MLA cache, so 256K costs ~4.5 GB of
VRAM in F16 rows (~17 KB a token) and ~2.5 GB in 8-bit ones (the sliding-window rings are
another ~0.6 GB / ~0.35 GB). Maya's own setup measured Maya
quants only up to 32K, so its recommendation stops there — 256K runs, and the engine reads the
n-gram table from the SSD in both engines. `drafting = dfly2` takes the size's 0.9 GB DFly2
drafter; the MTP block Maya prefers for Maya-S is another 7.5 GB of download (`drafting = mtp`).

**Hy4-Flash's cache has two formats, neither of them 4-bit.** `maya-hy4 --kv` takes `auto`
(F16 rows wherever the context fits in VRAM), `f16` and `q8` (the latent's 512 values as int8
in blocks of 32 with an F16 scale, the rotated 64 in F16 — 672 bytes a row against 1152, the
indexer's rows F16 against F32, the sliding-window rings too). `int8`, `k8v4` (int8 K +
4-bit V) and `q4_0` are the GLM (`maya generate`) and Qwen engines' values: Hy4 has no 4-bit
V, so neither int8/int4 nor int4/int4 exists for it. The rows' rounding costs nothing
measurable (KL divergence 0.193 against F16's 0.200 on the 2048-token file, decode and prompt
speed the same). **KV streaming** is `--kv-streaming auto` by default: the rows past
`--kv-resident` (32768) move to pinned RAM and come back over PCIe as a token's indexer picks
them, with `--kv-spill` for a drive when the RAM is short too. `auto` streams only where the
context does not fit in VRAM otherwise, so with `kv = q8` at 256K nothing is streamed and every
position stays resident; `HY4_KV_MORE=1` (opt-in) would also stream for more experts in VRAM,
but not beside the DFly2 drafter — and `--kv-streaming on` itself switches the drafter off
("the DFly2 drafter is off with KV streaming"). A fixed cache does not lend its unused room to
experts; `HY4_KV_GROW=1` (opt-in, one GPU, no streaming) does that between answers, at the cost
of the answers' last bits moving with the placement. The rest of the VRAM accounting on a
3090 at 256K: the plan fills whatever the cache leaves with routed experts (~2.5 MB a blob;
820 of 20992 in VRAM with F16 rows, 1886 with `q8`), and the 4888 MB "prompt buffers" are the
4096-token chunk's staging (`--chunk`), not the cache.

### Files, ports, state

| What                                                               | Where                                                   |
| ------------------------------------------------------------------ | ------------------------------------------------------- |
| GGUF shards, n-gram table, drafter, mmproj                         | `~/.cache/huggingface/hub` (shared with `llama-server`) |
| symlinks to them, under Maya's names, + Maya's pack                | `$PREFIX/opt/maya/models/<size>/`                       |
| app tree, compiled engine (`build/maya-hy4`), run configs, `data/` | `$PREFIX/opt/maya/`                                     |
| engine stamp (src hash, archs, targets, lib dirs)                  | `$PREFIX/opt/maya/build/MAYA-BUILD.json`                |
| prepared signature per profile                                     | `$PREFIX/opt/maya/prepared/<model>.json`                |
| server log                                                         | `maya.log` in the invoking directory                    |

`models.ini`'s `[Hy4-Flash]` names the model the way llama.cpp downloads models —
`hf = peasantsmith/Hy4-Flash-Maya-GGUF:Maya-S` — and that resolves to the same blobs Maya uses,
not to a second copy. Three details make that work, and all three are load-bearing:

- llama.cpp's `-hf` downloader (`common/hf-cache.cpp`) _is_ a Hugging Face cache: it honours
  `LLAMA_CACHE` / `HF_HUB_CACHE` / `HF_HOME` / `XDG_CACHE_HOME` and defaults to
  `~/.cache/huggingface/hub`, with `blobs/`, `snapshots/` and `refs/` — no `~/.cache/llama.cpp`
  unless something older left one there. blobs are content-addressed (the xet layout nests them
  under `blobs/<ab>/<sha>`), so a file whose bytes are already cached is not downloaded again.
- The tag is matched as a whole filename token (`(^|[-./])TAG[.-]`) against `.gguf` model files,
  so `Maya-S` selects `Maya-S/…-Maya-S-IQ2_S-00001-of-00002.gguf`, `get_split_files()` adds its
  `…-00002-of-00002.gguf` sibling, and `Maya-XS/…` is left alone. That sibling has the same
  content hash as the `Maya-XS` copy `download.json` names, so it is a snapshot symlink, not a
  download — `llama-model-loader.cpp` requires it because `split.count = 2` and it derives the
  sibling's name from shard 1.
- `no-mmproj = true` is mandatory for this model: llama-server would otherwise fetch the mmproj
  sidecar and mtmd then refuses it ("the hy_v4_flash projector needs a text model with M-RoPE
  rope sections"), failing the whole load.

`hf =` follows the repo's `refs/main`, so llama.cpp tracks the Hub while `maya.ini`/the wrapper
pin `download.json`'s commit (`9d73294` when this was written); the pinned commit is a snapshot
under the same blobs. Pointing `model =` at a path under `$PREFIX/opt/maya/models/…` instead
would pin llama.cpp to Maya's revision — that is the trade, not a save: both name the same
files.

Both Pi launchers run `scripts/maya/inject-model.sh` beside the Strata injector: every profile
becomes a model of the `maya` provider (`openai-completions`, reasoning on, images only when
the profile does not set `no-vision`), with the id from the installed run config's
`model_name` (or the family's default id before it is prepared). `llama-benchy-maya` reads the
model id off the live server and picks the tokenizer for it, like `llama-benchy-strata`.

`MAYA_UPDATE_CHECK=0` is set by the tasks: the dashboard's Update button would `git pull` into
the cache copy of the app tree, and a version bump here is a recipe bump. CI only compiles
the engine (`maya.yml`: `pixi install -e maya`, then the `maya-hy4` binary, its stamp and its
dynamic links); no model files are involved (118 GB per family stays out of reach). Starting
Maya from inside the Pi sandbox
unshares cgroups and caps its RAM detection, as with Strata — start it from the host when the
expert tier matters.

### What the Hy4-Flash deployment taught

- **`maya.log`'s `engine` step is the disk-space check.** Maya's own free-space check runs
  _before_ it looks at `--model-dir`'s files if the flag is missing; with it, the files'
  116 GB count as present and only the pack (~1 GB) is new.
- **The pack records absolute paths.** It lives inside the model folder
  (`models/<size>/maya-hy4/`), which is why the model folder is part of the prepared
  signature: move the environment and the pack is stale, not silently wrong. Rebuilding it is
  `maya-install` (links from the cache, no download, one pack pass).
- The Hub's `Maya-S/` folder holds **both** shards of this GGUF (`…-00001-of-00002.gguf` and
  `…-00002-of-00002.gguf`, the n-gram table); `tools/hy4/download.json` names the `Maya-XS/`
  copy of shard 2 because it is the one file every size shares. Same bytes, one blob — which is
  why the wrapper fetches the shared copy rather than a per-size duplicate.
- **llama.cpp's Hy4-Flash entry needs the fork's tag.** Upstream mid-2026 added a
  `ggml_needs_scale` guard in `src/llama-model-loader.cpp` that _throws_ for a matmul weight of a
  scale-needing type without a `<name>.scale` tensor. This model's `per_layer_token_embd` (the
  63 GB Engram table, `f8_e4m3`, in Maya's quant and AngelSlim's Tencent Q4_K_M alike) has none,
  and `hy-v4-flash.cpp` never applies one — it reads rows with `ggml_get_rows`. The source recipe
  pins **`crusaderky/llama.cpp` tag `crusaderky-b13046`** — upstream `b13046` plus the fork's
  branch: the perplexity collision measure and a commit that exempts `TENSOR_READ_LAZY` weights
  from both throws (`create_tensor`, and `done_getting_tensors` through a name set `create_tensor`
  fills — the loader's own `lazy.has()` is empty in the memory-fit pass and with lazy reading
  off). Do not repoint this recipe at a plain mainline tag: `[Hy4-Flash]` would stop loading. The
  **binary** recipes download upstream release assets, which carry the guard and no exemption, so
  they cannot load this GGUF at all. The cache is MLA (one latent a position), so
  `cache-type-k` and `cache-type-v` must be equal — llama.cpp refuses `q5_0`/`q4_0` for this
  model. And `no-mmproj = true` is required (see above): the vision tower this set ships is one
  mtmd refuses, and attaching it fails the load.

## OpenDesign (`design` env, `pixi-recipes/opendesign/`)

[OpenDesign](https://github.com/nexu-io/open-design) is a local-first design product:
an Express daemon plus static Next.js UI on `127.0.0.1:7456`, driving Pi over
`pi --mode rpc` (`apps/daemon/src/runtimes/defs/pi.ts`). Pi comes from the `pi` recipe,
not this one.

`build.sh` reproduces upstream's Dockerfile stage with conda Node + pnpm:
`pnpm install --frozen-lockfile`, daemon/web builds, `pnpm --filter @open-design/daemon
deploy --legacy --prod`, then cleanup. Its assumptions are asserted:

- `version:` is the git tag `open-design-v<version>`, not the root `package.json` version;
  `source:` fetches that tag's archive with its exact sha256.
- `pnpm_version` must equal the tag's `packageManager`; Node `>=24,<25` is a run
  requirement, and pnpm/Python/compilers are not.
- `better-sqlite3` is compiled from pinned source (`npm_config_build_from_source=true`
  scoped to its rebuild), then `require()`d under the build Node after cleanup.
- `RESOURCE_TREES` mirrors upstream's `BUNDLED_RESOURCE_TREES`; count and non-emptiness
  are asserted.
- Layout: daemon at `opt/opendesign/apps/daemon`, UI at `apps/web/out`, ten trees under
  `resources/` for `OD_RESOURCE_ROOT`; `${PREFIX}/bin/opendesign` is a relative symlink
  to upstream's `od.mjs` (renamed to avoid shadowing coreutils `od`).
- Cleanup removes host absolute paths (`.modules.yaml`, `.bin/`) and non-x86-64 native
  payload; the 34 MiB `napi-v3/linux/arm64` stays inside the ~1 GiB guardrail (960 MiB
  installed at 0.27.0; cold install ~3 min on CI).

`scripts/smoke-opendesign.sh` is the packaged-tree acceptance test: empty `HOME`, fresh
data/resource roots, static UI and six resource endpoints, plugin paths, `app.sqlite`,
localhost-only listener, SIGTERM frees the port, no build tools left in the env.
`scripts/smoke-opendesign-sandbox.sh` checks the launcher's mount contract from outside
the namespace. `design` has no Pi/Git launcher tasks (they stay in `pi-launcher` /
`git-launcher`), is linux-64 only, and `pixi install -e design` is safe from the sandbox
unlike `-e agents`. Bump the tag with the **update-opendesign** skill.

### Launchers

`pixi r opendesign <workspace> [-- <args>]` runs the daemon in the foreground in one
bubblewrap namespace (no nested sandbox); loopback is shared with the host. Mounts:
read-only `/`; tmpfs `/dev`, `/proc`, `/tmp`, `/home`, `/root`, `/run`, except read-only
`/run/systemd/resolve`; read-write workspace, `~/.od`, the design prefix's `home/.pi`,
and selected host Pi config files/sessions; read-only design prefix, `scripts/git-guards`,
`~/.gitconfig`, `~/.config/git`, `~/.config/gh`; tmpfs `~/.pi/agent/intercom`.

Load-bearing choices:

- `OD_DATA_DIR=~/.od` is the single shared state root (SQLite DB, projects, credentials,
  plugin/skill state). A per-workspace root meant a fresh install per directory; one
  daemon at a time, since two writers would corrupt `app.sqlite`. `~/.open-design` is
  deliberately not bound, so deploy tokens and local profiles do not persist.
- `OD_INSTALLATION_DIR=~/.od/installation` (the prefix is read-only and the daemon
  writes there at boot). `PI_BIN=$PREFIX/bin/pi` is the raw binary, never a launcher.
  `PI_CODING_AGENT_DIR` is the host `~/.pi/agent`, bound read-write for Pi's writes.
- `OD_SANDBOX_MODE` stays unset; bubblewrap is the isolation. `--no-git` binds no
  credential at all (`PI_GIT_GUARD=blocked`, empty `GH_CONFIG_DIR`, tokens unset): absence
  of a token is the enforcement, the env layers are UX. `OD_BIND_HOST=127.0.0.1` always;
  `--host` is refused, `--port` is consumed (default 7456). No CUDA devices or host
  caches. The launcher runs `inject-pi-extensions.sh` but not `scripts/strata/inject-model.sh`
  (Python), so Strata's provider entry is the normal Pi launcher's job.
- Not validated end-to-end yet: a real design turn with the packaged extension set. The
  smoke test only asserts `/api/agents` reports Pi available via `pi --list-models`.

`pixi r opendesign-unsafe` is the full-host path (warning on every launch; `--bind`
ignored; `--no-git` refused). `~/.local/bin/opendesign` supplies the caller's cwd as
workspace and base64-encodes other args. Both launchers are exercised in
`.github/workflows/opendesign.yml`; the sandbox step needs AppArmor.

## Sandboxes and wrappers

### `bwrap-pi.sh`

Read-only `/`; tmpfs `/tmp`, `/home`, `/root`, `/run`; workdir bound read-write (or a
temp dir for `-`); `$CONDA_PREFIX` and `$PIXI_ROOT` read-only; `~/.cache` binds through;
`--unshare-all --share-net --die-with-parent`. Needs `/etc/apparmor.d/bwrap` (`pixi r
install-apparmor`).

`--bind` / `--ro-bind <dir>` repeat, mount at the same host path, and are checked with
`realpath -e`. They are emitted before the workdir bind, so the workspace wins over an
ancestor read-only bind; a bind of an ancestor of an existing mount detaches it. Mount
lists are bash arrays expanded as `"${array[@]}"` — never space-joined strings — since
paths may contain spaces and bwrap silently creates truncated bind targets.

CUDA passthrough binds every `/dev/nvidia*` device and `/proc/driver/nvidia` when the
driver is loaded, after a best-effort `nvidia-modprobe -u -c=0` for `/dev/nvidia-uvm`.

GitHub access is https-only by default: `~/.gitconfig`, `~/.config/git`, `~/.config/gh`
read-only, no SSH/credential/agent sockets. `/run` is a tmpfs so keyring, SSH and docker
sockets are unreachable (AF_UNIX connect() works across read-only mounts); only
`/run/systemd/resolve` is re-exposed for DNS. The gh token must be in plain `hosts.yml`
storage — a keyring token is invisible in the sandbox because its D-Bus socket lives in
`/run`; `install-git.sh` migrates it. `scripts/git-guards/` provides PATH wrappers and a
`pre-push` hook injected via `GIT_CONFIG_COUNT` → `core.hooksPath`; fetch/pull,
fast-forward pushes and gh reads/writes for issues/PRs are allowed, while force-push,
ref/post deletion, state-changing reviews, repo mutations and raw API writes are blocked.
Aliases, `git send-pack`, `core.hooksPath` overrides and `gh api` mutations are covered.
This is a guard layer, not a security boundary: absolute-path binaries, the readable
token with raw HTTP, and unauthenticated network access remain. Use a fine-grained PAT
plus server-side rulesets; use `pi --no-git` to remove credentials entirely.

Pi-specific behavior: mounts `$CONDA_PREFIX/home/.pi` as `~/.pi`, binds host
`~/.pi/agent/{auth,trust,settings,models,caveman}.json` and `sessions/`, and gives
`~/.pi/agent/intercom` a fresh tmpfs. `inject-pi-extensions.sh` and
`scripts/strata/inject-model.sh` run on the host before bwrap; the latter adds every `strata.ini`
profile (QFN, Inkling, Hy4) as a model of the `strata` provider and appends missing ones to
an existing provider. A git worktree workspace binds the main repo's common `.git`
read-write. On exit, `skills`, `AGENTS.md` and
`keybindings.json` are rsynced back into `pixi-recipes/pi-home/` (`--no-times` to avoid
needless recipe rebuilds). All `PIXI_*`/`CONDA_*` and `HERDR_*` control vars are unset.
`WAYLAND_DISPLAY`/`DISPLAY` are unset too and `PI_CLIPBOARD_OSC52=1` is set: the
sandbox cannot reach the compositor, so Pi's `wl-copy`/`xclip`/`xsel` writes fail and
it would report "Clipboard unavailable" for every copy-on-select. With the display
variables gone Pi treats the session as headless and emits OSC 52 instead, which
herdr's host-side client turns into a real clipboard write. Copy works; pasting the
host clipboard into Pi (and clipboard image paste) still does not.
`pi-unsafe.sh` grants full host access, symlinks the packaged `agent/npm` into
`~/.pi/agent`, and refuses `--no-git` rather than pretending to enforce it.

### Wrappers and Herdr

`pixi r install` runs seven installers (bin, AppArmor, clipboard, renderers, git, memlock,
oomd); `install-bin.sh` symlinks the `~/.local/bin` wrappers and installs the herdr
desktop entry. Wrappers `cd` into the repo, pass your cwd as the workspace, and forward
other args base64-encoded in `_FWD_ARGS`; they resolve relative bind paths against your
cwd and route `--no-sandbox` to the `*-unsafe` task. Calling the pixi task directly needs
a `--` separator before any flag (`pixi run pi --no-git` alone treats the flag as the
workspace). `run-herdr.sh` registers the file-viewer plugin and strips `$CONDA_PREFIX/bin`
from PATH so panes use the sandbox wrapper, not the raw Pi binary.

pi-subagents' `machine: "local"` / saved Herdr machines do not work inside this sandbox:
`~/.config/herdr` and `/run` are absent, so the server socket is unreachable and the
launcher unsets all `HERDR_*` variables. Background/foreground children inherit the
namespace, binds and `--no-git` contract. `worktree: true` gets
`PI_SUBAGENTS_WORKTREE_DIR=$HOME/.herdr/worktrees` bound read-write for git roots.
`herdr integration install pi` is intentionally not installed.

### CI

`.github/workflows/{lint,llamacpp,pi,opendesign,maya}.yml`. `maya.yml` builds the maya
recipe so the `maya-hy4` CUDA engine compile is exercised (no GPU needed, 120-minute cap);
the model files never enter CI. Every Pi step has
`timeout-minutes: 10` as a backstop for turns that finish but leave an idle SSE socket
open; `pi.yml` also caps the job at 30 minutes. The model is `LFM2.5-230M` (147 MB, fast
on a cold runner); its tool calls are guesses, so `-nt` keeps pure-text steps honest and
a `--tools bash` step may emit a question instead of a command. The wrapper steps use
`working-directory: ../dummy` to avoid prefilling this repo's large `AGENTS.md` on a
small CPU-only model. Both Pi and llamacpp workflows cache
`~/.cache/huggingface/hub` under `hf-hub-<os>-${{ hashFiles('models.ini') }}`; the model
pin belongs in the key because an existing cache entry is never overwritten.
`llamacpp.yml` has no job timeout because source backends legitimately compile for a
long time.

## Python tooling

### `scripts/gguf_common.py`

Stdlib-only header parser shared by `gguf-meta-extract.py` (pytools) and `perplexity.py`
(llamacpp envs). Holds `GGML_SIZES`/`quant_info`/`tensor_nbytes`, `parse_header`,
`Truncated`, `read_header`, and `GgufHeader`.

- `ARCH_LAZY_TENSORS`: `per_layer_token_embd.weight` on `gemma4`, `qwen4exp`,
  `deepseek41` and `hy_v4_flash` is read lazily from the mmap (n-gram hash tables, up to
  a quarter of a Qwen3.8-Flash-Next file). Such bytes are on disk, not resident weights
  or VRAM. Keep this table in sync with `git grep -l TENSOR_READ_LAZY src/models/`.
- `LAZY_AUTO_MIN_BYTES` (4 GiB), `LAZY_MODE_FLAG` (`--lazy-mode`/`-lzm`): lazy reads
  depend on size, the flag and mmap support, not on `--load-mode`.
- `GgufHeader.sizes()` / `TensorSize`: sizes come from the GGUF **offset column**, not
  `GGML_SIZES`, because a fork may renumber type ids. A table/gap mismatch beyond
  alignment (32) takes the gap; `renumbered_types()` reports those ids.
- `lazy_tensor_names(metadata)` / `GgufHeader.lazy_bytes(names)`: the arch lives in
  split 0's metadata but the tensor may sit in any shard, so merge metadata first.

### `scripts/kv_cache_common.py`

Stdlib-only KV sizing shared by `perplexity.py`, `perplexity-report.py` and
`gguf-meta-extract.py`. `BPW`/`resolve_bpw` (bits per weight including block overhead),
`ModelKV` (attention/SWA/compressed groups, head dims, loop count, exact tail),
`CompressedKV` (side caches and context-independent buffers),
`KVARN_FALLBACK`, `KVARN_HEAD_DIMS` (128/256/512; unsupported head dims refuse to start),
and `MODEL_KV`/`resolve_model(ref)` (hand-curated geometries from GGUF headers).

> All KV arithmetic belongs in `ModelKV`; callers must not derive bytes. Curate hparams
> verbatim from GGUF headers, and count **cache layers**, not `block_count`: hybrid
> recurrent blocks have no KV, MTP blocks may be excluded, and looped models count visits
> (Qwen3.5/3.6: 16 cache layers out of 65 blocks; SenseNova-Loop-9B: 14 + 42 visits).

### `scripts/perplexity_common.py`

Stdlib-only flag/log primitives: `canon`/`ALIASES` (llama.cpp's exact flag spellings),
`iter_cmd_options`/`parse_cmd_args` (valueless flags → `True`, last value wins),
`cmd_signature` (run identity, ignoring KLD/neutral/placement keys so a resumed sweep
survives changes in offload policy), `iter_runs`/`LogRun`/`ModelFile` (log parsing,
including split blocks left by a killed run; `ModelFile.resident = size - lazy`), and
`select_model_files` (which GGUF `-hf <repo>:<tag>` loads: case-insensitive tag followed
by `.` or `-`, first repo-listing match, one model only, sidecars excluded). Feed it the
**repository listing**, not the local cache; `perplexity.py` fetches that via the Hub API
and falls back to the cache offline.

### `scripts/perplexity.py`

Runs `llama-perplexity` over a cross-product of options against one logits dump. YAML:
`common`, `baseline`, `cross-product` (lists of option dicts), optional `include`/
`exclude`, `max_eta_factor`. `label:` becomes `# LABEL:`; duplicate keys across one
product are an error; `exclude` matches all its keys; asymmetric KVarN, an exact-cache
tail and finer value than key quants are auto-dropped; `--file`/`--ctx-size`/`--chunks`/
`--kl-divergence-base` in a combo are hard errors. Combos whose `:quant` tags resolve to
the same file are collapsed. The baseline runs twice (dump creation and noise floor);
completed runs are skipped by `cmd_signature`, output appends to `perplexity.log`.

### `scripts/perplexity-report.py`

Parses `perplexity.log` into interactive HTML + Markdown/SVG reports. X axis is total
VRAM = **resident** weights (`lazy=` bytes get their own "On disk" column) + KV cache at
the run's context; one KLD frontier is drawn on every chart. Labels show only what the
sweep varied and name models by the file loaded, not the `-hf` tag. X ranges are shared
across charts, Y ranges local; `--cache-type-*`/`--author`/`--whitelist` filter runs
without recomputing labels or colours.

### `scripts/gguf-meta-extract.py`

Range-fetches only GGUF headers (8 MiB → 512 MiB) to dump per-tensor CSV and stderr
estimates without downloading weights. Sizes come from `GgufHeader.sizes`;
`bits_per_weight = total_bytes * 8 / n_points`. Stderr reports weight buckets (routed
experts and fraction activated, shared experts, dense FFN, ngrams, other), KV estimates
at 256k across `KV_QUANTS`, fixed overhead, and MSA indexer streams. Totals split into
resident / on-disk ngrams / all weights, plus an activated-weights line for MoE and
looped models. The KV estimate derives `ModelKV` from the GGUF's own hparams
(`n_embd_k_gqa(il) = key_length * head_count_kv(il)`), never from `MODEL_KV`.

Architecture knowledge absent from GGUFs lives in tables here, mirroring llama.cpp:
`_ARCH_SWA_PATTERN`, `_ARCH_FULL_ATTN_INTERVAL` (hybrids with scalar `head_count_kv`),
`_recurrent_state_group()`, `_ARCH_MTP_NO_CACHE`, `_ARCH_INDEXER_KV`,
`_ARCH_INDEXER_SIDE_CACHE` with `_INDEXER_KPOOL_ROW_SLOTS`,
`_ARCH_INDEXER_TOP_K_GATED`, `_ple_conv_state_group()`, `_ARCH_K_ONLY_CACHE`,
`_ARCH_NO_KVARN`, `_DSV4_HYBRID_FULL` (`ernie5_5`: per-layer `compress_ratios` pick the
layer group **and** the row width — ratio 0 is a full-context `[kv | rope | indexer key]`
row, ratio 128 is a compressed `hca` cache, its 128-token raw window and the f32
compressor state, all at `key_length_swa`), `_ARCH_EXACT_KV` (graphs that assert an
unquantized K, so only an unquantized f16 / bf16 KV cache can run), `_loop_schedule`
(repeated
passes and aliased visits), DeepSeek-V4 / V4.1 side caches, and SWA tail clamps. `-v` adds
the per-group KV derivation.

### `scripts/llama-cpp-changelog.py`

Deterministic markdown changelog between git refs of any fork. Defaults: repo = active
`fork:` in the source recipe (`--repo` overrides), `from` = recipe's
`# Last sync with main at <tag>` comment if present, else that fork's active/commented
pin, `to` = latest stable `bNNNN`/`vX.Y.Z` tag. Commits-only git clone cache per fork at
`~/.cache/llama-cpp-changelog/<owner>-<repo>.git` (`LLAMA_CPP_CHANGELOG_CACHE` overrides);
PR bodies need `GITHUB_TOKEN`/`GH_TOKEN`. The **llama-cpp-changelog** skill summarizes its
output.

### `sample-data/context-bench/`

Books `16k.txt` … `256k.txt` with 20 strict-fact questions each and matching
`<size>.answers.txt` keys; `AGENTS.md` is the no-tools system prompt. `run_benchmark.py`
reads a Pydantic-validated TOML config (`[model tag]` tables: `url`, optional keys,
required `ctx-size` list), sends each book via the `openai` client, and grades normalized
answers into `PASS`/`NO ANSWER`/`WRONG` with `grade = (#PASS − #WRONG)/20`. Grading is
deterministic; inspect `raw_answers` for correct-but-off-format replies.

## Common commands

```bash
# Environments (source builds compile llama.cpp; binary envs do not)
pixi install -e llamacpp-source-cuda
pixi install -e agents

# Serving
pixi run -e llamacpp-source-cuda llamacpp-start                  # logs to llama-server.log
pixi run -e llamacpp-source-cuda llamacpp-start --host-ram 16G   # simulate a 16 GiB host
pixi run -e llamacpp-source-cuda llamacpp-stop
pixi run -e llamacpp-source-cuda llamacpp-restart
pixi run -e llamacpp-source-cuda llama-list-devices
pixi run -e llamacpp-source-cuda llama-hello

# Strata
pixi install -e strata
pixi run strata-start
pixi run strata-install
pixi run strata-stop
pixi r strata-help

# Maya (one engine per model family, compiled on the first start)
pixi install -e maya
pixi r maya-install Hy4                  # fetch the files, compile maya-hy4, write the config
pixi r maya-start Hy4                    # serve on :8086 (also prepares on a first start)
pixi r maya-restart Hy4
pixi r maya-stop
pixi r maya-help Hy4
pixi run llama-benchy-maya

# Agents. Exactly one positional arg (workspace, `-` = temp dir); flags go after `--`.
pixi run pi /path/to/workspace
pixi run pi /path/to/workspace -- --no-git
pixi run pi /path/to/workspace -- --ro-bind /path/to/reference
pixi run pi-unsafe /path/to/ws            # full host access, debugging only
pixi run herdr
# …or, after `pixi r install`, from any directory:
pi
pi --no-git

# OpenDesign
pixi install -e design
pixi r opendesign /path/to/workspace              # 127.0.0.1:7456
pixi r opendesign-help
pixi r opendesign-unsafe /path/to/workspace       # refuses --no-git
pixi run -e design bash scripts/smoke-opendesign.sh
pixi run -e design bash scripts/smoke-opendesign-sandbox.sh  # needs AppArmor

# Benchmarks and analysis
pixi run -e llamacpp-source-cuda perplexity -c perplexity.yaml
pixi run perplexity-report perplexity.log -o perplexity-report
pixi run llama-benchy
pixi r llama-benchy-strata
pixi run context-bench sample-data/context-bench/config.toml -o results.toml
pixi run gguf-meta-extract https://huggingface.co/unsloth/GLM-5.2-GGUF/tree/main/UD-IQ1_S -o glm.csv
pixi r llama-cpp-changelog [from] [to]
pixi run openrouter-models z-ai/glm-5.3

# Building packages
pixi build
pixi build --path pixi-recipes/llama-cpp-source
pixi build --path pixi-recipes/strata
```

The file-viewer plugin needs a Herdr key binding (e.g. `prefix+f` → `herdr plugin action
invoke open-file-viewer --plugin herdr-file-viewer`) and `herdr server reload-config`.
Optional renderers (`glow`/`delta`/`bat`) come from `pixi r install-file-viewer-renderers`.

## Rules for coding agents

- **Always run `pixi r lint` after changing files**, and fix what it reports. Linting rewrites files, so re-read from disk before editing further.
- **After changing anything under `pixi-recipes/`, run `pixi install -e <env>`** for every environment using that recipe. A green lint does not mean the recipe builds.
- **Never edit `pixi.lock`** — regenerate with `pixi lock` (or `pixi lock -e <env>`).
- **Never change `fork:` in a llama-cpp recipe** without an explicit request, and never hardcode a commit SHA where `${{ fork }}` / `${{ version }}` belongs. Bump versions through the **update-llama-cpp** skill.
- **`${PREFIX}` only exists inside build scripts** — never reference it elsewhere.
- **Symlinks into `${PREFIX}/bin` must be relative** (`../opt/llama/...`) for prefix portability.
- **Windows scripts run under the MSYS2 bash shipped by the environment** (`m2-bash`, `m2-coreutils`, `m2-grep`, `m2-sed` on win-64): a plain `bash` from PATH resolves to WSL and loses the pixi env. Don't use `jq`, `nc`, `pkill`/`pgrep`, or `ln -s`. Use `node -e` for JSON, `curl` for ports, `taskkill` behind an `$OSTYPE == msys*` branch, and `cp -r` or an NTFS junction (`cmd //c 'mklink /J <link> <target>'`) instead of symlinks. Add another `m2-*` package if needed.
- **All three platforms are targeted**: `linux-64`, `linux-aarch64`, `win-64`.
- **`bwrap-pi.sh` binds only what Pi needs to work on the project.** Do not add host paths to it for maintenance tasks. Maintenance on `pixi-llm-recipes` is a special case: before touching any host directory outside the workspace, check the running bwrap command for an explicit `--bind` / `--ro-bind` of every such path supplied by the user. If one is missing, stop and ask for it; never widen the sandbox or write data into the `/home` tmpfs instead.
- **Never run `pixi install -e agents` from inside the bwrap sandbox — it leaves a half-extracted env.** The workdir bind shadows the read-only prefix mount; env sync deletes files, then fails with EBUSY on the host-bound `home/.pi/agent/settings.json`. Repair from the host. `pixi update` / `pixi lock` are lockfile-only and safe in the sandbox.
- **`--host-ram <size>` simulates a smaller host** with a transient systemd user scope and cgroup v2 `MemoryMax`, swap off: the only limit that accounts for mmap page cache. Linux with delegated memory controller only; warmed page cache stays charged to its earlier run, and pinned memory that does not fit gets the server OOM-killed (use `load-mode = mmap`).

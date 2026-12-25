# pixi-llm-recipes

My personal setup for running LLMs locally and using them with the [pi](https://pi.dev) coding agent.
Everything lives in [pixi](https://pixi.sh/) environments: no Docker, nothing to install by hand.
Clone the repo, `pixi install`, and everything is pinned and reproducible.

## A word of warning

This is tuned for my own machine, which mounts an NVIDIA RTX 3090 with 24 GB of VRAM.
Model sizes, context lengths and quantization choices all reflect that constraint; on a
different GPU you will want to adjust `models.ini` and pick different models.

The old `models.ini` from the RTX 3080 (10 GB) era is at the
[RTX3080 tag](https://github.com/crusaderky/pixi-llm-recipes/blob/RTX3080/models.ini).

## Quickstart

### Linux

```bash
curl -fsSL https://pixi.sh/install.sh | sh  # One-off installation
pixi r install  # One-off installation of several components
pixi r llamacpp-start  # Start llama.cpp server for local models
cd /path/to/workspace && pi  # Just like regular pi, but managed by pixi and sandboxed
herdr  # Terminal multiplexer / agent orchestrator
pixi r llamacpp-stop
pixi r uninstall
```

### Windows

```bash
powershell -ExecutionPolicy Bypass -c "irm -useb https://pixi.sh/install.ps1 | iex"  # One-off installation
pixi r llamacpp-start  # Start llama.cpp server for local models
pixi r pi-unsafe /path/to/workspace  # Just like regular pi, but managed by pixi
pixi r llamacpp-stop
```

## Inference engine variants

This project builds [llama.cpp](https://github.com/ggml-org/llama.cpp) by default.
[BeeLLaMA.cpp](https://github.com/Anbeeld/beellama.cpp) is available as a commented-out
variant in the recipes (`pixi-recipes/llamacpp-*/recipe.yaml`); swap the
active/commented `fork:` blocks to switch to it.

There are multiple pixi environments to choose from:

| Environment              | Build            | Backend  | Linux x64 | Linux ARM | Windows x64 |
| ------------------------ | ---------------- | -------- | --------- | --------- | ----------- |
| `strata-cuda`            | from sources     | CUDA 13  | ✅        | 🔴        | 🔴          |
| `strata-rocm`            | from sources     | ROCm 10  | ✅        | 🔴        | 🔴          |
| `maya-cuda`              | from sources     | CUDA 13  | ✅        | 🔴        | 🔴          |
| `maya-rocm`              | from sources     | ROCm 10  | ✅        | 🔴        | 🔴          |
| `llamacpp-source-cpu`    | from sources     | CPU only | ✅        | ✅        | 🔴          |
| `llamacpp-source-cuda`   | from sources     | CUDA 13  | ✅        | 🔴        | 🔴          |
| `llamacpp-source-vulkan` | from sources     | Vulkan   | ✅        | ✅        | 🔴          |
| `llamacpp-source-rocm`   | from sources     | ROCm 10  | ✅        | 🔴        | 🔴          |
| `llamacpp-binary-cpu`    | pre-built binary | CPU only | ✅        | ✅        | ✅          |
| `llamacpp-binary-cuda`   | pre-built binary | CUDA 13  | ✅        | 🔴        | 🔴          |
| `llamacpp-binary-vulkan` | pre-built binary | Vulkan   | ✅        | 🔴        | ✅          |
| `llamacpp-binary-rocm`   | pre-built binary | ROCm 10  | ✅        | 🔴        | 🔴          |

Binary environments are faster to install; source environments can be adapted to compile
PRs and forks.

### Dependencies for ROCm (AMD GPUs)

`strata-rocm`, `maya-rocm` and `llamacpp-source-rocm` compile against the **system** ROCm
rather than conda packages, because conda-forge does not ship hipBLAS/rocBLAS (nor the
HIP compiler and device libraries as one toolchain). They expect **ROCm 10** from AMD's
apt repo at `https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/`, installed under
`/opt/rocm/core-10.0`, and target `gfx1150` (Strix Point / Gorgon Point iGPU) by default.
Override the target with `LLAMA_GPU_TARGETS=<gfx…>`,
`STRATA_HIP_ARCHITECTURES=<gfx…>` or `MAYA_HIP_ARCHITECTURES=<gfx…>` before installing
the environment; other targets also need the matching `amdrocm-core10.0-<gfx>` apt
package. `LLAMA_ROCM_PATH`, `STRATA_ROCM_PATH` and `MAYA_ROCM_PATH` select a different
ROCm install, which must then also be present at runtime — unlike the self-contained
CUDA/Vulkan builds. The CUDA environments (`strata-cuda` and `maya-cuda`) do not need ROCm.

## llama.cpp

To start llama.cpp interactively (you will be asked on which environment you want to run):

```bash
pixi r llama-version       # llama-server --version
pixi r llama-list-devices  # llama-server --list-devices (output changes with backend!)
pixi r llama-hello         # Download a model, load it, prompt "Hello world" and exit
pixi r llamacpp-start      # Start the llama-server router in the background on port 9931
pixi r llamacpp-stop
pixi r llamacpp-restart
```

Alternatively, you can select an environment non-interactively:

```bash
pixi r -e llamacpp-source-cuda llamacpp-start
```

## Strata

[Strata](https://github.com/Niko1221/Strata) serves various models with OpenAI-,
Anthropic- and Responses-compatible APIs. Profiles live in `strata.ini`; the default
port is **8082**.

```bash
pixi install -e strata-cuda      # (optional) compile the engine; strata-rocm on AMD (`strata` is the CUDA alias)
pixi r -e strata-cuda strata-install QFN        # (optional) prepare Qwen3.8-Flash-Next (case insensitive)
pixi r -e strata-cuda strata-install Inkling    # (optional) prepare Inkling-2-Mini
pixi r -e strata-cuda strata-install Hy4        # (optional) prepare Hy4-Flash
pixi r -e strata-cuda strata-install Qwen4      # (optional) prepare Qwen4-35B-A3B
pixi r -e strata-cuda strata-start QFN          # Start server for Qwen3.8-Flash-Next
pixi r -e strata-cuda strata-start Inkling      # Start server for Inkling-2-Mini
pixi r -e strata-cuda strata-start Hy4          # Start server for Hy4-Flash
pixi r -e strata-cuda strata-start Qwen4        # Start server for Qwen4-35B-A3B
pixi r -e strata-cuda strata-restart QFN        # Restart a named model
pixi r -e strata-cuda strata-stop               # Stops whichever profile is running
pixi r -e strata-cuda strata-help QFN           # Everything you can put in that profile
```

Derived state (`.strata` builds, packs, MTP layers, preparation records) lives in
`~/.cache/strata-data`.

GGUFs are downloaded into the Hugging Face cache (`~/.cache/huggingface/hub`),
shared with llama-server. Strata's other user files stay within the Pixi environment.
The server's log goes to `strata.log` in the project root directory.

Both pi launchers (`pi` and `pi-unsafe`) add every profile in `strata.ini` to
`~/.pi/agent/models.json` as models of the `strata` provider. An existing `strata`
provider keeps its hand-edited base URL and model entries; only missing profile models
are appended.

On Ubuntu 24.04, strata cause random restarts of the whole X server.
`pixi r install-oomd` (part of `pixi r install`) prevents them.

## Maya

[Project Maya](https://github.com/mw00/project-maya) is very similar to Strata, but
supports different models. Profiles live in `maya.ini`; the default port is **8086**.

```bash
pixi install -e maya-cuda    # the app, engines, and Python runtime; maya-rocm on AMD (`maya` is the CUDA alias)
pixi r -e maya-cuda maya-install Hy4      # fetch the model files, link them, build the pack, write the config
pixi r -e maya-cuda maya-install Qwen4
pixi r -e maya-cuda maya-start Hy4        # serve Hy4-Flash (case insensitive; prepares first if it has to)
pixi r -e maya-cuda maya-start Qwen4
pixi r -e maya-cuda maya-restart Hy4      # restart a named model
pixi r -e maya-cuda maya-stop             # stop whichever profile is running
pixi r -e maya-cuda maya-help Hy4         # every parameter you can put in that profile
```

Pass `-e maya-rocm` instead of `-e maya-cuda` on an AMD GPU; pixi prompts when a task
exists in both environments and `-e` is omitted. `maya-rocm` sets `MAYA_BACKEND=hip` and
enables the Gorgon Point host's `gfx1150` override; both environments keep their own run
configs (`build/MAYA-BUILD.json` for CUDA, `build-hip/MAYA-BUILD.json` for ROCm).

GGUFs are downloaded in `~/.cache/huggingface/hub`, shared with llama.cpp and Strata.
Both pi launchers add every profile in `maya.ini` as a model of the `maya` provider.
Like Strata, Maya is exposed to `systemd-oomd`; `pixi r install-oomd` prevents the
issue.

## Models

All models were carefully cherry-picked and tuned.

Strata and Maya models are configured in `strata.ini` and `maya.ini`; start one with
`pixi r strata-start <model>` / `pixi r maya-start <model>`. Llama.cpp models are
defined in `models.ini` (llama-server's native preset format) and served on demand by
the router started with `pixi r llamacpp-start`.

| Engine                | Model              | bpw  | Disk size | Context        | VRAM<sup>1</sup>     | Prefill<sup>2</sup> | Decode<sup>2</sup> | Vision |
| --------------------- | ------------------ | ---- | --------- | -------------- | -------------------- | ------------------- | ------------------ | ------ |
| Maya                  | Hy4-Flash          | 2.76 | 110 GiB   | 256k q8        | 20.1 GiB<sup>3</sup> | 354 tok/s           | 23 tok/s           | ✅     |
| Strata                | Hy4-Flash          | ~3.2 | 139 GiB   | 256k int8      | 21.1 GiB<sup>3</sup> | 459 tok/s           | 10 tok/s           | ✅     |
| llama.cpp<sup>4</sup> | Hy4-Flash          | 2.76 | 110 GiB   | 256k q5        | 21.1 GiB<sup>3</sup> | 128 tok/s           | 18 tok/s           | ✅     |
| Strata                | Qwen3.8-Flash      | 3.49 | 79 GiB    | 256k int8      | 19.5 GiB<sup>3</sup> | 1,690 tok/s         | 60 tok/s           | ✅     |
| llama.cpp             | Qwen3.8-Flash      | 3.49 | 79 GiB    | 256k q5/q4     | 22.0 GiB<sup>3</sup> | 189 tok/s           | 35 tok/s           | ✅ CPU |
| Strata                | Qwen4-35B-A3B      | 4.57 | 31 GiB    | 1M int8        | 20.7 GiB<sup>3</sup> | 4,778 tok/s         | 271 tok/s          | ✅     |
| llama.cpp             | Qwen4-35B-A3B      | 4.57 | 31 GiB    | 256k q5/q4     | 20.5 GiB<sup>3</sup> | 1,125 tok/s         | 123 tok/s          | ✅     |
| Maya                  | Qwen4-35B-A3B      | 4.57 | 31 GiB    | 128k q8        | 18.8 GiB<sup>3</sup> | 191 tok/s           | 84 tok/s           | 🔴     |
| Strata                | Inkling-2-Mini     | 3.50 | 12 GiB    | 256k int8/int4 | 13.5 GiB             | 2,027 tok/s         | 92 tok/s           | ✅     |
| llama.cpp             | Inkling-2-Mini     | 3.58 | 12 GiB    | 256k q4        | 18.6 GiB             | 1,633 tok/s         | 77 tok/s           | ✅     |
| llama.cpp             | Majorana-1         | 1.72 | 5.4 GiB   | 256k q4        | 10.9 GiB             | 1,319 tok/s         | 77 tok/s           | ✅     |
| Strata                | Muse-Glimmer-1.5   | 4.50 | 19 GiB    | 256k q8        | —                    | —                   | —                  | ✅     |
| llama.cpp             | Muse-Glimmer-1.5   | 4.50 | 14 GiB    | 256k q5/q4     | —                    | —                   | —                  | ✅     |
| llama.cpp             | Qwen3.8-27B        | 3.84 | 14 GiB    | 256k q5        | 21.8 GiB             | 1,300 tok/s         | 66 tok/s           | ✅     |
| llama.cpp             | Ternary-Bonsai-2.5 | 2.31 | 7.4 GiB   | 256k q5/q4     | 16.5 GiB             | 1,300 tok/s         | 90 tok/s           | ✅     |
| llama.cpp             | MiniCPM5-15B-A2.5B | 4.86 | 8.5 GiB   | 512k q5/q4     | 18.1 GiB             | 5,631 tok/s         | 170 tok/s          | 🔴     |
| llama.cpp             | LFM3-1.7B          | 6.56 | 1.5 GiB   | 256k q8/q5     | 3.8 GiB              | 16,048 tok/s        | 239 tok/s          | 🔴     |
| llama.cpp             | LFM3-VL-2B         | 6.57 | 1.6 GiB   | 128k q8/q5     | 3.3 GiB              | 15,800 tok/s        | 238 tok/s          | ✅     |
| llama.cpp             | LFM2.5-230M        | 5.26 | 147 MiB   | 32k q8/q5      | 724 MiB              | 59,000 tok/s        | 600 tok/s          | 🔴     |

**Notes:**

All benchmark numbers in this table were measured on the **CUDA** setup (RTX 3090); the
ROCm backends are supported but remain unbenchmarked here.

- <sup>1</sup>Process total measured by nvidia-smi on RTX 3090
- <sup>2</sup>Measured with `llama-benchy` on RTX 3090 with
  [gpu-unlock](https://github.com/Zagitta/gpu-unlock).
- <sup>3</sup>Experts offloaded to host RAM; frequently used ones are cached on GPU
- <sup>4</sup>Needs llama.cpp patch (applied in `llamacpp-source-*` environments).

### Estimating model size and VRAM

`gguf-meta-extract` inspects a GGUF model on Hugging Face **without downloading it**: it
fetches only the header (a few MB, never the multi-GB tensor payload), parses the tensor
table, and writes a per-tensor CSV file (layer, tensor_name, geometry, n_points, quant,
bytes_per_point, total_bytes, bits_per_weight). It also prints a summary to stderr:

- model weights split into routed-expert (`*_exps.*`), shared-expert (`*_shexp*`), dense
  FFN (`ffn_{gate,up,down}`) and everything-else, plus the fraction of routed-expert
  weight actually activated per token on MoE models;
- a KV-cache size estimate at 256k tokens across several cache quantizations (`f16`,
  `q8_0`, `kvarn4`, `kvarn3`), derived from the model's hyperparameters (GQA, per-layer
  head counts, sliding-window attention, and MLA/latent caches);
- various overheads in VRAM.

Set `HF_TOKEN` for private/gated repos.

```bash
# Whole quant directory:
pixi r gguf-meta-extract https://huggingface.co/unsloth/GLM-5.2-GGUF/tree/main/UD-IQ1_S
# A single file or * glob pattern, when several variants share one folder:
pixi r gguf-meta-extract 'https://huggingface.co/YanissAmz/Hy3-295B-A21B-GGUF/blob/main/Hy3-UD128*'
```

### Tweaking models

`models.ini` is heavily commented. You should read it and tweak it for your needs.

### Locked-memory limit (`mlock`)

`models.ini` sets `mlock = true` for smaller models, so llama-server locks the model
weights into RAM and the kernel can never page them out. Even without memory pressure
from other applications this drastically speeds up prefill of partially spilled MoE
models, as it prevents an extra copy when transferring tensors to VRAM. The flag needs a
high locked-memory limit; the stock Ubuntu default of `ulimit -l` can be as low as 8192
(8 MiB), far too small for multi-GiB models.

`pixi r install-memlock` (part of `pixi r install`) raises the limit to unlimited by
writing `/etc/security/limits.d/99-memlock.conf` (needs sudo). PAM only applies that at
login, so **log out and back in (or reboot)** afterwards. Verify with `ulimit -l`, which
should print `unlimited`.

### Simulating a smaller host (`--host-ram`)

Caps the RAM **and page cache** llama-server gets, to see how a model behaves on a
machine with less RAM than this one (Linux + systemd only; off by default):

```bash
pixi r llamacpp-start --host-ram 16G  # cgroup v2 MemoryMax, swap disabled
systemctl --user status llama-server-9931.scope  # prints "Memory: … (max: …)"
```

Use it with `load-mode = mmap`: mlock'd weights can't be evicted, so the server is
OOM-killed instead of paging. Drop the page cache first
(`sudo sysctl -w vm.drop_caches=3`), or weights left warm by a previous run remain free
to the capped one.

## The pi coding agent

[pi](https://pi.dev) is configured so that only configuration lives in `~/.pi`. All
extensions are installed ephemerally in your pixi environment.

### Skills

Pi advertises skills at startup and loads their full instructions on demand. Ask for a
skill by name or invoke it explicitly with `/skill:<name>`.

Skills under `.agents/skills/` are available only when pi starts in this repository:

- `llamacpp-changelog` — summarize llama.cpp changes between refs
- `test-git-auth` — verify sandboxed GitHub authentication and policy guards
- `update-all` — refresh all pinned recipes and the lockfile
- `update-herdr-file-viewer` — update [herdr-file-viewer](https://github.com/smarzban/herdr-file-viewer)
- `update-herdr` — update [Herdr](https://herdr.dev/)
- `update-llamacpp` — update both llama.cpp recipes
- `update-maya` — update the Maya recipe (version pin, the llama.cpp commit and requirements)
  and rebuild its engines
- `update-opendesign` — update the OpenDesign recipe and rebuild the `design` environment
- `update-pi-extensions` — refresh pinned Pi extension versions
- `update-strata` — update the Strata recipe (version pin, the llama.cpp commit its
  engine builds against, requirements) and rebuild the engine

Skills under `pixi-recipes/pi-home/skills/` are packaged into pi's environment and are
available in every workspace:

- `autoreview` — review and fix a PR or local branch, apply fixes immediately, and push
  and monitor CI. Used to review a PR written by another one of your agents; NOT a PR
  from another person.
- `git-worktree` — create Git worktrees that integrate well with the Pi sandbox and Herdr
- `use-gh-cli` — use authenticated `gh` for GitHub operations

### Extensions

The `pi-extensions` conda package installs a pinned selection of pi plugins, so the agent
setup is versioned and reproducible:

| Extension                                                                            | Purpose                                              |
| ------------------------------------------------------------------------------------ | ---------------------------------------------------- |
| [pi-btw](https://pi.dev/packages/pi-btw)                                             | build-time workspace tooling                         |
| [pi-intercom](https://pi.dev/packages/pi-intercom)                                   | messaging between pi sessions in the same sandbox    |
| [pi-llama-cpp](https://pi.dev/packages/pi-llama-cpp)                                 | zero-config llama.cpp integration                    |
| [pi-ollama-cloud](https://pi.dev/packages/pi-ollama-cloud)                           | Ollama cloud model provider + web search / web fetch |
| [pi-subagents](https://github.com/nicobailon/pi-subagents)                           | spawn sub-agents for complex tasks                   |
| [pi-token-speed](https://pi.dev/packages/pi-token-speed)                             | token throughput monitoring                          |
| [pi-usage-extension](https://pi.dev/packages/@tmustier/pi-usage-extension)           | tokens usage tracking                                |
| [rpiv-ask-user-question](https://pi.dev/packages/@juicesharp/rpiv-ask-user-question) | stop and ask the user when in doubt                  |
| [caveman](https://github.com/JuliusBrussee/caveman)                                  | drastically reduce output tokens consumed            |
| [rtk](https://github.com/rtk-ai/rtk)                                                 | drastically reduce input tokens consumed             |

**Note:** `pi install` is wiped the next time your pixi environment is regenerated.
Update `pixi-recipes/pi-extension/recipe.yaml` instead.

### Sandboxed vs. unsandboxed

By default pi runs inside a bubblewrap container: read-only root filesystem and no access
to `/home` beyond the workspace directory you point it at. This is the recommended way to
run it (Linux only). Available CUDA and ROCm GPUs are accessible from inside the
Linux sandbox.

```bash
pixi r install                        # One-off (also sets up limited GitHub access)
cd /path/to/workspace && pi           # Sandboxed
pi --bind /data                       # Bind extra directories into the sandbox
pi --ro-bind ../shared                # Bind extra directories read-only
pi --no-git                           # No GitHub credentials (untrusted prompts)
```

For full host access, or on Windows, there is an escape hatch:

```bash
pi --no-sandbox                                    # Linux
pixi r pi-unsafe /path/to/workspace                # Windows
pixi r pi-unsafe /path/to/workspace -- -p "Hello"  # Windows; pass arbitrary parameters (note --)
```

## OpenDesign

[OpenDesign](https://github.com/nexu-io/open-design/) is a local-first design tool,
integrated with [pi](https://pi.dev).

```bash
pixi install -e design          # build the daemon + static web UI
pixi r opendesign ~/my-designs  # serve the UI on http://127.0.0.1:7456 (loopback only)
cd ~/my-designs && opendesign   # same (after `pixi r install`)
pixi r opendesign-help
```

Everything runs inside a bubblewrap sandbox. OpenDesign's state — database, projects,
credentials and settings — lives in `~/.od`, shared across all workspaces, so you can
only run one OpenDesign daemon at a time. The daemon drives the packaged Pi over RPC, so
your existing Pi login, providers and GitHub policy apply.

```bash
pixi r opendesign ~/my-designs -- --no-git           # hide GitHub credentials
pixi r opendesign ~/my-designs -- --bind ../ref      # add extra read-write directory to the sandbox
pixi r opendesign ~/my-designs -- --ro-bind ../ref   # add extra read-only directory to the sandbox
pixi r opendesign ~/my-designs -- --port 7457        # different port
pixi r opendesign-unsafe                             # no sandbox
```

`pixi r opendesign-unsafe` is the only option available on Windows.

## herdr

[herdr](https://herdr.dev) is an agent-first terminal multiplexer and coding-agent
orchestrator. It is packaged as a conda recipe in `pixi-recipes/herdr/` and installed
alongside pi.

Linux:

```bash
pixi r install      # One-off
herdr               # Launch herdr
```

After `pixi r install` you can also launch herdr directly from your
Gnome/Unity start menu.

Windows:

```bash
pixi r herdr        # Launch herdr
```

### herdr-file-viewer plugin

herdr comes with [herdr-file-viewer](https://github.com/smarzban/herdr-file-viewer)
pre-installed and pre-configured, bound to the following keyboard shortcuts:

- Ctrl+F: open it in a split pane
- Alt+F: open it in a new tab

`pixi r install` also installs its optional Markdown/terminal renderers (`delta`, `bat`,
`glow`) when missing, so files render nicely inside the viewer.

## git worktrees

For a Git project, the sandbox also binds `~/.herdr/worktrees/<project>` read-write — the
same location where Herdr creates new worktrees when you right-click a space and select
"New worktree". Agents can see and use every existing worktree, and changes persist when
pi exits. New worktrees created by the agent land in the same tree and can be added with
"Open worktree". Likewise, starting pi in a worktree (anywhere) always includes the main
project in the sandbox. Do not create worktrees outside the project directory or
`~/.herdr/worktrees/<project>`.

## git and GitHub CLI

The `agents` environment bundles `git` and the [GitHub CLI](https://cli.github.com/)
(`gh`) from conda-forge. They are available as plain commands in the `agents` environment
and on `PATH` inside both sandboxes:

```bash
pixi r git status
pixi r gh pr list
```

`pixi r install` sets GitHub access up with `gh auth login`, the `gh` https credential
helper, and your `git` identity.

By default the agent can act as you on GitHub under a **non-destructive policy**.
Authentication is https + the gh token only: no ssh keys and no ssh-agent socket are
visible inside the sandbox (they are unscopeable full-write credentials). `~/.config/gh`
is bound read-only.

- **Allowed**: `git` fetch/pull and fast-forward pushes; creating branches; all `gh`
  reads (CI logs, PRs, issues, releases); creating and editing issues, PRs, and
  comments, and creating new releases.
- **Blocked**: force-push, deleting remote branches and tags, deleting any post, editing
  releases, `close`/`merge`/`lock` and other state changes, repo and admin mutations,
  and raw `gh api` mutations.

#### IMPORTANT WARNING

This policy is a safety layer, not a security one. It prevents a genuinely incompetent
agent from doing irreversible damage. It will not stop a malicious agent from wiping out
your remote GitHub account or stealing data from private remote repositories.

To reduce the blast radius, you may manually:

- authenticate `gh` with a fine-grained PAT scoped to the repos the agent may touch
  (contents/issues/PRs read-write, nothing else);
- put force-push prevention server-side: a separate bot identity plus repo rulesets that
  deny it, with your own account in the bypass list so your own unsandboxed shell stays
  unrestricted.

You can start pi with the `--no-git` flag for untrusted prompts that are secure against
a malicious actor (at least as far as GitHub credential are involved). Note that this
has undesirable side effects, like being unable to read posts and Actions logs on a
public repository.

```bash
pi --no-git
```

Note that nothing, in any case, stops the agent from accidentally corrupting the local
`.git` directory. **Always sync to a remote repository** to be able to recover from
disasters.

`pixi r pi-unsafe` and `pi --no-sandbox` apply no policy at all; any `git` and `gh`
command you can execute from your terminal, the agent can too.

To verify everything is wired up before starting real work (leaves zero remote clutter —
the push check is a `git push --dry-run`): `pi "run the test-git-auth skill"`.

## Benchmarking

`llama-benchy` measures tok/s throughput against a live llama-server, so start one first
(e.g. `pixi r -e llamacpp-source-cuda llamacpp-start`). `pixi r llama-benchy` with no
argument lists the model aliases defined in `models.ini`; pass one as `--model <alias>`.

`llama-benchy-strata` and `llama-benchy-maya` do the same for Strata and Maya: they read
the model name off the live server's `/v1/models` and the port off the ini file, so they
always measure whatever is actually loaded, and they pick the matching tokenizer (pass
`--tokenizer` after `--` to override it).

```bash
pixi r llama-benchy --model <model alias>
pixi r llama-benchy-strata
pixi r llama-benchy-strata -- --pp 4096 8192 --runs 5   # anything after -- goes to llama-benchy
pixi r llama-benchy-maya
```

### Model and KV cache quantization quality

`perplexity` runs `llama-perplexity` over a cross-product of arbitrary command-line
options, measuring KL divergence against a single high-precision baseline. One sweep can
vary the cache quants (`cache-type-k`/`cache-type-v`/`kv-tail-tokens`), the model
quantization (`hf-repo`), or both. Edit `perplexity.yaml`, then:

```bash
pixi r -e llamacpp-source-cuda perplexity -c perplexity.yaml
pixi r perplexity-report perplexity.log -o perplexity-report
```

`perplexity-report.py` parses the log and generates an HTML report (interactive Chart.js
plot) plus a Markdown report with static SVGs. Each run is labelled with whatever the
sweep varied — `q8_0/q5_1 t1024`, `UD-Q4_K_XL`, `LiquidAI:Q8_0`, or
`UD-Q4_K_XL|q8_0/q5_1 t1024` — and the x-axis cost is total VRAM: the model weights (read
off the log's own provenance) plus the KV cache at the projected context.

[`perplexity/README.md`](perplexity/README.md) holds committed sweeps with the numbers
and per-model reports.

### Long-context recall

`context-bench` measures how well a model recalls discrete facts scattered through a long
context (16k–256k tokens), and how — or whether — that degrades under pressure such as a
quantized KV cache. With a llama-server running:

```bash
pixi r context-bench sample-data/context-bench/config.toml -o results.toml
```

It is an extractive needle-recall task, which is deliberately robust: it will not show
the KV-cache quantization harm that `perplexity` does, and its run-to-run variance is
large. See [`sample-data/context-bench/README.md`](sample-data/context-bench/README.md)
for how to read the numbers without over-interpreting them.

#!/usr/bin/env python3
"""Benchmark whatever Strata is serving right now.

The model name is read off the live server's ``/v1/models``, so the run measures the model
that is actually loaded instead of one written down in ``pixi.toml``: change ``model`` in
``strata.ini``, restart, and this follows it. The port comes from ``strata.ini`` too
(``STRATA_PORT`` or ``--port`` override it; failing both, the port an installed run config was
prepared with).  A port that answers nothing is not the end of it: every other port an
installed run config records is tried too, so a server left running on the port strata.ini
had before the last edit is still the one that gets measured.

    pixi run llama-benchy-strata
    pixi run llama-benchy-strata -- --pp 4096 8192 --runs 5
    pixi run llama-benchy-strata -- --depth 235929        # 90% of a 256K window

Anything after ``--`` goes to llama-benchy itself. A nonzero ``--depth`` measures decoding
with a pre-filled context: llama-benchy loads that context first, then measures a request
against it. ``--no-cache`` is dropped in that case, since it would send
``cache_prompt=false`` and defeat the point.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ``llama_benchy_book`` lives one level up, in ``scripts/``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import flag_value, installed_ports, resolve_port, strata_args  # noqa: E402
from llama_benchy_book import seed_book_cache  # noqa: E402

#: Qwen4 has its own tokenizer, in a subfolder of the model repo. llama-benchy accepts a
#: local tokenizer.json path, so hand it the pinned file from the shared Hub cache.
QWEN4_TOKENIZER_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_TOKENIZER_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
QWEN4_TOKENIZER_FILE = "tokenizer-compat/tokenizer.json"


def qwen4_tokenizer() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=QWEN4_TOKENIZER_REPO,
        revision=QWEN4_TOKENIZER_REVISION,
        filename=QWEN4_TOKENIZER_FILE,
    )


#: what this project asks llama-benchy for: no prefix cache to hit, 7 runs, 128 generated
#: tokens. Everything else is llama-benchy's own default. The tokenizer is added per model.
BASE_ARGS = [
    "--no-cache",
    "--runs",
    "7",
    "--pp",
    "8192",
    "--tg",
    "128",
]

#: llama-benchy cuts the corpus into token counts with a local tokenizer, but Strata's
#: /v1/models has no tokenizer field. Most families here share Qwen3.8-Flash-Next's;
#: these two do not. A `--tokenizer` after `--` still wins over whichever one is picked.
DEFAULT_TOKENIZER = "Qwen/Qwen3.8-Flash-Next"
TOKENIZERS = (
    ("hy4-flash", "tencent/Hy4-flash"),
    ("inkling-2-mini", "thinkingmachines/Inkling-2-Mini"),
    ("qwen4-35b-a3b", qwen4_tokenizer),
)


def tokenizer_for(model_id: str) -> str:
    """The local tokenizer matching the model the live server says it serves."""
    name = model_id.casefold()
    tokenizer = next(
        (tokenizer for marker, tokenizer in TOKENIZERS if marker in name),
        DEFAULT_TOKENIZER,
    )
    return tokenizer() if callable(tokenizer) else tokenizer


def models_at(base: str) -> list[dict]:
    """What the server lists at /v1/models."""
    with urllib.request.urlopen(f"{base}/models", timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    data = payload.get("data")
    return (
        [model for model in data if isinstance(model, dict)]
        if isinstance(data, list)
        else []
    )


def pick(models: list[dict]) -> dict | None:
    """The model itself, preferring the one the server says is loaded.

    Strata lists an alias as its own entry beside the model it stands for (#297), each with
    an `alias_of`, and marks the model `loaded` or `unloaded` the way llama-server's router
    does. The aliases answer under their own name, so benchmarking one measures the same
    model with a worse label.
    """
    real = [model for model in models if not model.get("alias_of")] or models
    for model in real:
        if (model.get("status") or {}).get("value") == "loaded":
            return model
    return real[0] if real else None


def main() -> int:
    # pixi hands the `--` separator through, and llama-benchy has no use for it
    extra = [a for a in sys.argv[1:] if a != "--"]
    pairs = strata_args()

    ports: list[str] = []
    for port in [resolve_port(pairs), *installed_ports()]:
        if port and port not in ports:
            ports.append(str(port))
    if not ports:
        print(
            "no port to ask: set `port` in strata.ini, or start the server with "
            "pixi run strata-start",
            file=sys.stderr,
        )
        return 1

    tried: list[str] = []
    base = ""
    model: dict | None = None
    for port in ports:
        candidate = f"http://127.0.0.1:{port}/v1"
        try:
            models = models_at(candidate)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            reason = getattr(exc, "reason", None) or str(exc)
            tried.append(f"{candidate}: {reason}")
            continue
        found = pick(models)
        if found is None:
            tried.append(f"{candidate}: no model listed")
            continue
        if not any("meta" in m for m in models):
            # Strata's entries carry meta.n_ctx; a server without them is not Strata
            print(
                f"note: {candidate} does not answer like Strata (no meta.n_ctx)",
                file=sys.stderr,
            )
        base, model = candidate, found
        break

    if model is None:
        print("no Strata server answered:", file=sys.stderr)
        for line in tried:
            print(f"  {line}", file=sys.stderr)
        print(
            "start it with pixi run strata-start (the port is `port` in strata.ini, and "
            "STRATA_PORT or --port override it)",
            file=sys.stderr,
        )
        return 1

    model_id = str(model.get("id") or "")
    n_ctx = (model.get("meta") or {}).get("n_ctx")
    print(f"Strata at {base}: {model_id}" + (f", {n_ctx} tokens" if n_ctx else ""))

    argv = [
        "--tokenizer",
        tokenizer_for(model_id),
        *BASE_ARGS,
        "--base-url",
        base,
        "--model",
        model_id,
    ]
    api_key = flag_value(pairs, "--api-key")
    if api_key:
        argv += ["--api-key", api_key]
    argv += extra
    depths: list[int] = []
    for i, value in enumerate(extra):
        if value != "--depth":
            continue
        for word in extra[i + 1 :]:
            if word.startswith("-"):
                break
            if word.isdigit():
                depths.append(int(word))
    if depths and any(depth > 0 for depth in depths):
        # A prefix cache is only useful if requests are allowed to populate it.
        argv = [a for a in argv if a != "--no-cache"]
        if "--enable-prefix-caching" not in argv:
            argv.append("--enable-prefix-caching")
    print(f"llama-benchy corpus: {seed_book_cache()}", flush=True)
    argv = [sys.executable, "-m", "llama_benchy", *argv]
    print(" ".join(argv))
    return subprocess.run(argv, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())

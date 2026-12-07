#!/usr/bin/env python3
"""Benchmark whatever Maya is serving right now.

The model name is read off the live server's ``/v1/models``, so the run measures the model
that is actually loaded instead of one written down in ``pixi.toml``: change ``model`` in
``maya.ini``, prepare and start again, and this follows it.  The port comes from ``maya.ini``
too (``MAYA_PORT`` or ``--port`` override it); every other profile's port is tried as well, so
a server left running on the port ``maya.ini`` had before the last edit is still the one that
gets measured.

    pixi run llama-benchy-maya
    pixi run llama-benchy-maya -- --pp 4096 8192 --runs 5
    pixi run llama-benchy-maya -- --depth 235929        # 90% of a 256K window

Anything after ``--`` goes to llama-benchy itself.  A nonzero ``--depth`` measures decoding
with a pre-filled context: llama-benchy loads that context first, then measures a request
against it.  ``--no-cache`` is dropped in that case, since it would send
``cache_prompt=false`` and defeat the point.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ``llama_benchy_book`` lives one level up, in ``scripts/``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    flag_value,
    profiles,
    read_ini,
    select_profile,
    selected_profile,
)
from llama_benchy_book import seed_book_cache  # noqa: E402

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

#: llama-benchy cuts the corpus into token counts with a local tokenizer, but Maya's
#: /v1/models carries none. Most families here are not Qwen's; these are the ones whose own
#: tokenizer is a Hub repo. A `--tokenizer` after `--` still wins over whichever one is picked.
DEFAULT_TOKENIZER = "tencent/Hy4-flash"
TOKENIZERS = (
    ("hy4", "tencent/Hy4-flash"),
    ("inkling-2-mini", "thinkingmachines/Inkling-2-Mini"),
    ("inkling-2-small", "thinkingmachines/Inkling-2-Small"),
    ("ling-3.2-air", "inclusionAI/Ling-3.2-air"),
    ("qwen3.8-flash-next", "Qwen/Qwen3.8-Flash-Next"),
)


def tokenizer_for(model_id: str) -> str:
    """The local tokenizer matching the model the live server says it serves."""
    name = model_id.casefold()
    return next(
        (tokenizer for marker, tokenizer in TOKENIZERS if marker in name),
        DEFAULT_TOKENIZER,
    )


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
    """The model itself, preferring the one the server says is loaded."""
    for model in models:
        if (model.get("status") or {}).get("value") == "loaded":
            return model
    return models[0] if models else None


def ports(extra: list[str]) -> list[str]:
    """The port the active profile serves on, then every other profile's.

    MAYA_PORT and a `--port` after `--` name the profile being measured and win; the active
    profile's own `port` follows, then the rest of the file, so a server left running on the
    port maya.ini had before the last edit is still found.
    """
    out: list[str] = []
    override = os.environ.get("MAYA_PORT")
    if not override:
        for i, value in enumerate(extra):
            if value == "--port" and i + 1 < len(extra):
                override = extra[i + 1]
            elif value.startswith("--port="):
                override = value.split("=", 1)[1]
    if override:
        out.append(str(override))
    try:
        active = select_profile(selected_profile())
    except SystemExit:
        active = None
    found = [section for section, _aliases in profiles()]
    order = ([active] if active in found else []) + [s for s in found if s != active]
    for section in order:
        port = flag_value(read_ini(profile=section), "--port")
        if port and str(port) not in out:
            out.append(str(port))
    return out


def main() -> int:
    # pixi hands the `--` separator through, and llama-benchy has no use for it
    extra = [a for a in sys.argv[1:] if a != "--"]
    tried: list[str] = []
    base = ""
    model: dict | None = None
    for port in ports(extra):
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
        base, model = candidate, found
        break

    if model is None:
        print("no Maya server answered:", file=sys.stderr)
        for line in tried:
            print(f"  {line}", file=sys.stderr)
        print(
            "start it with pixi run maya-start <profile> (the port is `port` in maya.ini, and "
            "MAYA_PORT or --port override it)",
            file=sys.stderr,
        )
        return 1

    model_id = str(model.get("id") or "")
    n_ctx = (model.get("meta") or {}).get("n_ctx") or model.get("context_length")
    print(f"Maya at {base}: {model_id}" + (f", {n_ctx} tokens" if n_ctx else ""))

    argv = [
        "--tokenizer",
        tokenizer_for(model_id),
        *BASE_ARGS,
        "--base-url",
        base,
        "--model",
        model_id,
    ]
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

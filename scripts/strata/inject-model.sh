#!/bin/bash
# Point pi at the local Strata server, idempotently.
#
# pi keeps OpenAI-compatible endpoints in ~/.pi/agent/models.json, and bwrap-pi.sh binds the
# host's file into the sandbox, so what is written here is what a sandboxed pi reads too.
#
# Every section of strata.ini becomes a model of the `strata` provider, so switching
# profiles does not mean editing pi's config. Port and context come from that profile
# (STRATA_PORT etc. win for the active one), the model id from its installed run config or,
# before install, from setup.py's family/model tables. An existing `strata` provider keeps
# its hand-edited baseUrl and models; only the missing profile models are appended.

set -o errexit
set -o nounset

AGENT_DIR="${HOME}/.pi/agent"
MODELS="${AGENT_DIR}/models.json"

mkdir -p "${AGENT_DIR}"
if [ ! -f "${MODELS}" ]; then
    echo '{"providers": {}}' > "${MODELS}"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROFILES_JSON="$(python - "${SCRIPT_DIR}" <<'PY'
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
from common import (  # noqa: E402
    PROFILE_ENV,
    app_dirs,
    profiles,
    read_ini,
    resolve_context,
    resolve_model_name,
    resolve_port,
    select_profile,
    strata_args,
)

try:
    active = select_profile(os.environ.get(PROFILE_ENV))
    installed = bool(app_dirs())
    rows = []
    for section, _aliases in profiles():
        # STRATA_* overrides name the profile being *run*, not every profile in the file.
        pairs = strata_args([], profile=section) if section == active else read_ini(profile=section)
        try:
            port = resolve_port(pairs)
            context = resolve_context(pairs)
            if not (port and context and str(context).isdigit()):
                continue
            # no Strata installation: no family table to name the model, so the active
            # profile falls back to a generic entry
            model = resolve_model_name(pairs) if installed else None
            if not model and not installed and section == active:
                model = "strata"
        except SystemExit:
            continue
        if model:
            rows.append(
                {"profile": section, "id": model, "port": str(port), "context": str(context)}
            )
    rows.sort(key=lambda row: row["profile"] != active)
    print(json.dumps(rows))
except SystemExit:
    print("[]")
PY
)"

if [ "${PROFILES_JSON}" = "[]" ]; then
    echo "strata: neither strata.ini nor an installed run config says where Strata serves; models.json left alone"
    exit 0
fi

node - "${MODELS}" "${PROFILES_JSON}" <<'JS'
const fs = require("fs");
const [modelsPath, profilesJson] = process.argv.slice(2);
const profiles = JSON.parse(profilesJson);
const activePort = profiles[0].port;
const baseUrl = `http://127.0.0.1:${activePort}/v1`;
// A profile on another port cannot be served by the provider's one baseUrl.
const served = profiles.filter((p) => p.port === activePort);
if (served.length !== profiles.length) {
  const ports = profiles.filter((p) => p.port !== activePort).map((p) => p.port);
  console.log(`strata: skipping profiles on port(s) ${ports.join(", ")}; pi is pointed at :${activePort}`);
}

const models = JSON.parse(fs.readFileSync(modelsPath, "utf8"));
models.providers = models.providers ?? {};

function modelEntry(profile) {
  return {
    id: profile.id,
    name: `Strata (${profile.profile})`,
    reasoning: true,
    input: ["text", "image"],
    contextWindow: Number(profile.context),
    maxTokens: 16384,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
}

let existing = models.providers.strata;
if (existing) {
  // hand-edited: only report a stale port
  const port = (existing.baseUrl ?? "").match(/:(\d+)/);
  if (port && port[1] !== activePort) {
    console.log(`strata: models.json still points at :${port[1]}, the installed config serves :${activePort}`);
  }
} else {
  // openai-completions: this client reads Strata's reasoning_content, so thinking renders as thinking
  existing = { baseUrl, api: "openai-completions", apiKey: "strata", models: [] };
  models.providers.strata = existing;
}
existing.models = existing.models ?? [];
const have = new Set(existing.models.map((m) => m && m.id));
const missing = served.filter((p) => !have.has(p.id));
if (missing.length) {
  existing.models.push(...missing.map(modelEntry));
  fs.writeFileSync(modelsPath, JSON.stringify(models, null, 2) + "\n");
  console.log(
    `strata: added ${missing.map((p) => `${p.id} (${p.profile})`).join(", ")} to models.json (${baseUrl})`
  );
}
JS

#!/bin/bash
# Point pi at the local Maya server, idempotently.
#
# pi keeps OpenAI-compatible endpoints in ~/.pi/agent/models.json, and bwrap-pi.sh binds the
# host's file into the sandbox, so what is written here is what a sandboxed pi reads too.
#
# Every section of maya.ini becomes a model of the `maya` provider, so switching profiles
# does not mean editing pi's config. Port and context come from that profile (MAYA_PORT etc.
# win for the active one), the model id from its installed run config or, before Maya has
# prepared it, from the family's own id. An existing `maya` provider keeps its hand-edited
# baseUrl and models; only the missing profile models are appended.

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
    package_app_dirs,
    profile_rows,
    select_profile,
)

try:
    active = select_profile(os.environ.get(PROFILE_ENV))
    app = (package_app_dirs() or [None])[0]
    rows = [row for row in profile_rows(active, app) if row["port"] and row["context"]]
    for row in rows:
        # before a profile is prepared there is no config to read the server's own name from:
        # its Maya id, or the section name, keeps pi's model list stable either way
        row["id"] = row["id"] or row["model"] or row["profile"]
    print(json.dumps(rows))
except SystemExit:
    print("[]")
PY
)"

if [ "${PROFILES_JSON}" = "[]" ]; then
    echo "maya: neither maya.ini nor an installed run config says where Maya serves; models.json left alone"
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
  console.log(`maya: skipping profiles on port(s) ${ports.join(", ")}; pi is pointed at :${activePort}`);
}

const models = JSON.parse(fs.readFileSync(modelsPath, "utf8"));
models.providers = models.providers ?? {};

function modelEntry(profile) {
  return {
    id: profile.id,
    name: `Maya (${profile.profile})`,
    reasoning: true,
    input: profile.vision ? ["text", "image"] : ["text"],
    contextWindow: Number(profile.context),
    maxTokens: 16384,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
}

let existing = models.providers.maya;
if (existing) {
  // hand-edited: only report a stale port
  const port = (existing.baseUrl ?? "").match(/:(\d+)/);
  if (port && port[1] !== activePort) {
    console.log(`maya: models.json still points at :${port[1]}, the profile serves :${activePort}`);
  }
} else {
  // openai-completions: this client reads Maya's reasoning_content, so thinking renders as thinking
  existing = { baseUrl, api: "openai-completions", apiKey: "maya", models: [] };
  models.providers.maya = existing;
}
existing.models = existing.models ?? [];
const have = new Set(existing.models.map((m) => m && m.id));
const missing = served.filter((p) => !have.has(p.id));
if (missing.length) {
  existing.models.push(...missing.map(modelEntry));
  fs.writeFileSync(modelsPath, JSON.stringify(models, null, 2) + "\n");
  console.log(
    `maya: added ${missing.map((p) => `${p.id} (${p.profile})`).join(", ")} to models.json (${baseUrl})`
  );
}
JS

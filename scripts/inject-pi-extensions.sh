#!/bin/bash
# Replace the 'packages' section of ~/.pi/agent/settings.json with the packaged
# one, and ensure 'defaultTools' includes +codemode.
set -o errexit
set -o nounset

CONDA_CFG="$CONDA_PREFIX/home/.pi/agent/settings.json"
HOME_CFG=~/.pi/agent/settings.json

if [ ! -f "$HOME_CFG" ]; then
  echo '{}' > "$HOME_CFG"
fi

# node instead of jq, which is not packaged for Windows on conda-forge.
node -e '
const fs = require("fs");
const [condaCfg, homeCfg] = process.argv.slice(1);
const cfg = JSON.parse(fs.readFileSync(homeCfg, "utf8"));
cfg.packages = JSON.parse(fs.readFileSync(condaCfg, "utf8")).packages ?? null;
const tools = Array.isArray(cfg.defaultTools) ? cfg.defaultTools : [];
cfg.defaultTools = tools.includes("+codemode") ? tools : [...tools, "+codemode"];
fs.writeFileSync(homeCfg, JSON.stringify(cfg, null, 2) + "\n");
' "$CONDA_CFG" "$HOME_CFG"

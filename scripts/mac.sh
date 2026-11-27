#!/usr/bin/env bash
# Run the transcriber natively on an Apple Silicon Mac, on the Apple GPU.
# Docker on macOS can't reach the GPU, so this uses a local Python environment instead.
# Usage: scripts/mac.sh          (Ctrl-C to stop)
set -euo pipefail
cd "$(dirname "$0")/.."

TS=$(command -v tailscale || echo /Applications/Tailscale.app/Contents/MacOS/Tailscale)

# 1. Python environment (first run takes a few minutes; later runs a second).
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --quiet --python .venv/bin/python -e ".[mac]"
uv pip install --quiet --python .venv/bin/python --no-deps silero-vad==6.2.3

# 2. Public address: this Mac's Tailscale name, served by Funnel.
host=$("$TS" status --json | .venv/bin/python -c 'import json,sys; d=json.load(sys.stdin); print(d["Self"]["DNSName"].rstrip(".") if d.get("BackendState")=="Running" else "")')
if [ -z "$host" ]; then
  echo "Tailscale isn't connected. Sign in from the Tailscale menu bar icon, then run this again." >&2
  exit 1
fi
"$TS" funnel --bg --https=443 http://127.0.0.1:8765 >/dev/null

# 3. Settings: .env first, then Mac defaults for anything it leaves unset.
set -a
[ -f .env ] && . ./.env
set +a
export DATA_DIR="${DATA_DIR:-$PWD/data}"
export PUBLIC_BASE_URL="https://$host"   # always this Mac, never the PC
export HOST="${HOST:-127.0.0.1}"         # only Funnel reaches it, not the local network
export PYTHONUNBUFFERED=1

# caffeinate keeps the Mac awake while the server runs, so a job isn't cut off by sleep.
exec caffeinate -i .venv/bin/python -m transcribe_mcp

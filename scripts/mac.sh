#!/usr/bin/env bash
# Run the transcriber natively on an Apple Silicon Mac, on the Apple GPU.
# Docker on macOS can't reach the GPU, so this uses a local Python environment instead.
# Usage: scripts/mac.sh          (Ctrl-C stops everything it started)
#
# Tailscale: this runs its own small Tailscale node ("mac-transcriber", state in
# ~/.local/state/tailscale-mac) instead of the Tailscale app, because the app can't connect while
# UVA's VPN is on. Its traffic goes through scripts/v4proxy.py, which forces IPv4: that VPN
# accepts IPv6 connections and then drops them.
set -euo pipefail
cd "$(dirname "$0")/.."

TS_DIR="$HOME/.local/state/tailscale-mac"
SOCK="$TS_DIR/tailscaled.sock"
PROXY_PORT=8766
BREW_TS="$(brew --prefix 2>/dev/null || echo /opt/homebrew)/opt/tailscale/bin"
ts() { "$BREW_TS/tailscale" --socket="$SOCK" "$@"; }

# 1. Tools and Python environment (first run takes a few minutes; later runs a second).
[ -x "$BREW_TS/tailscaled" ] || brew install tailscale
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --quiet --python .venv/bin/python -e ".[mac]"
uv pip install --quiet --python .venv/bin/python --no-deps silero-vad==6.2.3

# 2. Tailscale node with Funnel. Leftovers from an earlier run are cleared first, and everything
# started here stops when this script exits (Ctrl-C, closed terminal, or kill).
pkill -f "tailscaled --tun=userspace-networking --statedir=$TS_DIR" 2>/dev/null || true
pkill -f "scripts/v4proxy.py $PROXY_PORT" 2>/dev/null || true
pkill -f -- "-m transcribe_mcp" 2>/dev/null || true
sleep 1
pids=""
cleanup() { trap - EXIT INT TERM HUP; [ -n "$pids" ] && kill $pids 2>/dev/null; exit 0; }
trap cleanup EXIT INT TERM HUP
mkdir -p "$TS_DIR"
.venv/bin/python scripts/v4proxy.py "$PROXY_PORT" & pids="$pids $!"
rm -f "$SOCK"
HTTPS_PROXY="http://127.0.0.1:$PROXY_PORT" HTTP_PROXY="http://127.0.0.1:$PROXY_PORT" \
  "$BREW_TS/tailscaled" --tun=userspace-networking --statedir="$TS_DIR" --socket="$SOCK" --port=0 \
  >"$TS_DIR/tailscaled.log" 2>&1 & pids="$pids $!"
until ts status --json >/dev/null 2>&1; do sleep 0.5; done
state() { ts status --json | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["BackendState"])'; }
for _ in $(seq 1 30); do case "$(state)" in Running|NeedsLogin) break;; esac; sleep 1; done
if [ "$(state)" != Running ]; then
  echo "Sign in to Tailscale (first run only): open the link below, on any device."
  ts up --hostname=mac-transcriber
fi
host=$(ts status --json | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
ts funnel --bg --https=443 http://127.0.0.1:8765 >/dev/null

# 3. Settings: .env first, then Mac defaults for anything it leaves unset.
set -a
[ -f .env ] && . ./.env
set +a
export DATA_DIR="${DATA_DIR:-$PWD/data}"
export PUBLIC_BASE_URL="https://$host"   # always this Mac, never the PC
export HOST="${HOST:-127.0.0.1}"         # only Funnel reaches it, not the local network
export WHISPER_BATCH="${WHISPER_BATCH:-2}" # Apple GPU memory peaks at ~10 GB with 2, ~25 GB with 8
export PYTHONUNBUFFERED=1

# caffeinate keeps the Mac awake while the server runs, so a job isn't cut off by sleep.
.venv/bin/python -m transcribe_mcp & server=$!
caffeinate -i -w "$server" & pids="$pids $server $!"
wait "$server"

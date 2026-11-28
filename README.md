# transcribe-mcp

A claude.ai connector that transcribes lecture recordings on your own PC's GPU, at no cost.
Attach an MP3 or M4A in a claude.ai chat and say **"Transcribe this"**. Claude sends the audio to
this server, Whisper transcribes it on the Radeon RX 7900 GRE, and Claude fixes the misheard words
(using your slides when you attach them). It replies with the whole transcript in one code block.

The transcript stays raw. Claude only fixes misheard or misspelled words. Grammar, "um"s, repeats
and punctuation stay as Whisper wrote them, and nothing is cut. Stretches of speech Whisper
couldn't transcribe show up as `[unclear 12:31–12:40]` instead of silently disappearing.

## How it fits together

```
claude.ai chat ──(MCP over HTTPS)──► Tailscale Funnel ──► WSL: 127.0.0.1:8765 ──► transcriber container
   │                                https://soybean-wsl.taila3fd19.ts.net         (Whisper on the GPU)
   └─ Claude's code sandbox ──(curl upload of the attached file)──┘
```

1. Claude calls `start_transcription` and gets a one-time upload link.
2. Claude runs `curl` in its code sandbox to send the attached file from `/mnt/user-data/uploads/`.
3. Claude calls `get_transcript` until it's done. Each call waits up to about 100 s, and the
   transcript comes back in parts of at most 25,000 characters.
4. Claude corrects the misheard words and replies.

## How the transcription works

- The audio is cut into pieces of up to 28 s, always in a pause (found by Silero voice detection),
  so no word is split and every second of audio is in exactly one piece.
- Each piece is decoded three ways: Whisper large-v3-turbo, Whisper large-v3, and turbo again with
  a generic prompt. With slide terms, a fourth: turbo without the terms. The most complete
  version is kept, and any phrase of 3+ words that only another version heard is merged in. In
  tests, a single pass dropped an occasional interjection or short phrase; this catches most of them.
- A piece that comes back as a repetition loop, or with far fewer words than its speech should
  produce, is decoded again. If it still looks thin, the text gets an `[unclear 12:31–12:40]` marker.

Measured on the RX 7900 GRE with a 64-minute two-person recording: **about 3 minutes** from upload
to finished transcript (3.6 with slide terms), about 8 GB of GPU memory. Setting `WHISPER_SECOND_MODEL=` (empty) in
`.env` halves the time, at the cost of an occasional dropped phrase.

## Daily use (on the PC, in WSL)

```bash
cd ~/Projects/transcribe-mcp
docker compose up -d --wait     # loads Whisper on the GPU, ready when the command returns
docker compose logs transcriber | grep -A1 "Connector URL"   # if you need the URL again
docker compose down             # when you're done; frees the GPU
```

The GPU can't run the transcriber and your vLLM server at the same time: vLLM takes about 14 of
the 16 GB and the transcriber needs about 8. If vLLM is running, the transcriber refuses to start and tells you to stop it first:

```bash
cd ~/Projects/vllm-serve && docker compose down
```

## One-time setup

### 1. Get the code onto the PC

```bash
git clone git@github.com:FluxxDB/transcribe-mcp.git ~/Projects/transcribe-mcp
cd ~/Projects/transcribe-mcp
cp .env.example .env            # defaults are fine
```

GPU access uses the same WSL bridge as `~/Projects/vllm-serve`: ROCm + ROCDXG on the host, from
`~/Projects/configs/windows/setup.sh`. If `rocminfo | grep gfx1100` lists the card, you're set.

### 2. Public HTTPS address (Tailscale Funnel)

This is already done on soybean-wsl. To redo it (for example on a new machine):

```bash
~/.local/opt/tailscale/tailscale --socket=$HOME/.local/state/tailscale/tailscaled.sock \
  funnel --bg --https=443 http://127.0.0.1:8765
```

The first time, it prints a link to enable Funnel for your tailnet; open it and approve. The
setting persists across restarts. To turn it off:
`... funnel --https=443 off`.

When the container is down, the address just returns an error, and Claude tells you to start the
transcriber.

### 3. First start

```bash
docker compose up -d --wait
docker compose logs transcriber | grep -A1 "Connector URL"
```

The first start builds the image (about 11 GB, mostly PyTorch for ROCm) and downloads the two
Whisper models (about 5 GB), so give it several minutes. Later starts take about 20 seconds.
The log prints a URL like:

```
https://soybean-wsl.taila3fd19.ts.net/<secret>/mcp
```

The secret is generated once and kept in `./data/secret`, so the URL never changes. Treat it like
a password: anyone with it can use your transcriber. To change it, delete it
(`sudo rm data/secret`: the container runs as root, like vLLM, so `data/` is owned by root) or set
`CONNECTOR_SECRET` in `.env`, restart, and update the connector in claude.ai.

### 4. Add the connector in claude.ai

1. claude.ai → **Settings → Connectors → Add custom connector**.
2. Name it "Transcriber" and paste the URL from step 3. Leave the authentication settings empty.
3. In **Settings → Capabilities**, keep **Code execution and file creation** on, with network
   access allowed to all domains (or at least `soybean-wsl.taila3fd19.ts.net`). Claude needs it to
   upload the file.
4. In a chat, make sure the connector is enabled (the tools menu under the message box).

### 5. Test it

Attach a lecture MP3 (and the slides, if you have them) and send "Transcribe this".

From the Mac, you can also run the whole flow without claude.ai:

```bash
uv run --with "mcp>=1.29,<2" python scripts/e2e.py "<connector URL>" ~/Downloads/lecture.mp3
```

## Running on a Mac instead (Apple Silicon)

When the PC is off, a Mac with an M-series chip can run the same transcriber on its GPU. Docker on
macOS can't use the GPU, so it runs in a local Python environment:

```bash
cd ~/Projects/transcribe-mcp
scripts/mac.sh                  # Ctrl-C to stop
```

The script sets up `.venv` (first run: a few minutes, plus the 5 GB of Whisper models), connects
the Mac to your tailnet as `mac-transcriber`, turns on Funnel, keeps the Mac awake while it runs,
and prints the connector URL. Ctrl-C stops everything it started.

Measured on an M5 Pro (24 GB) with 36 minutes of synthetic speech: **about 5 minutes per hour of
audio**, and about 8 with slide terms. `WHISPER_SECOND_MODEL=` (empty) in `.env` makes it faster, at
the cost of an occasional dropped phrase.

- **The Mac has its own connector URL**: `https://mac-transcriber.taila3fd19.ts.net/<secret>/mcp`,
  with its own secret in `data/secret`. Add it in claude.ai as a second connector, for example
  "Transcriber (Mac)", and enable whichever computer is on.
- **Tailscale:** the script runs its own Tailscale node from Homebrew, with its state in
  `~/.local/state/tailscale-mac`, and doesn't use the Tailscale app. The app can't connect while
  UVA's Cisco VPN is on, because that VPN accepts IPv6 connections and then drops them. The script's
  node sends its traffic through `scripts/v4proxy.py`, which forces IPv4. Tested with the VPN on. On the first run it prints a sign-in link; open it on any device.
- **If claude.ai's code execution only allows some domains,** add `mac-transcriber.taila3fd19.ts.net`.
- **Memory:** the Mac decodes 2 pieces at a time (`WHISPER_BATCH=2`), which peaks at about 10 GB.
  Larger batches are barely faster and peak far higher (about 25 GB at 8), which makes a 24 GB Mac
  swap and the transcriber stop answering.

## Settings (`.env`)

| Variable | Default | What it does |
|---|---|---|
| `WHISPER_MODEL` | `openai/whisper-large-v3-turbo` | Main Whisper model (Hugging Face id) |
| `WHISPER_SECOND_MODEL` | `openai/whisper-large-v3` | Second opinion on every piece; empty to turn off |
| `WHISPER_BATCH` | `8` | Pieces decoded at once |
| `WHISPER_LANGUAGE` | `en` | Fixed language (auto-detection can garble a file with a quiet start) |
| `PUBLIC_BASE_URL` | `https://soybean-wsl.taila3fd19.ts.net` | Used in upload links and the printed URL |
| `CONNECTOR_SECRET` | random, saved in `data/secret` | The secret path segment |
| `MIN_FREE_VRAM_GB` | `8` | Refuse to start below this much free GPU memory |
| `RETENTION_DAYS` | `30` | Raw transcripts are deleted after this |
| `PART_CHARS` | `25000` | Maximum transcript characters per `get_transcript` result |
| `HOST` | `0.0.0.0` (`127.0.0.1` on the Mac) | Address the server listens on |
| `HF_HOME` | `~/Projects/.huggingface` | Shared model cache (same as vLLM) |

## What's kept on the PC

- Uploaded audio is deleted as soon as its transcription finishes or fails.
- Raw transcripts (`data/transcripts/<job>.txt`, plus `.json` with timestamps) are kept for 30
  days. Ask Claude to "list my transcripts" to fetch an old one again without re-uploading.

## Troubleshooting

- **Claude says the connector can't be reached:** the container is down. Run
  `docker compose up -d --wait`.
- **"Not enough free GPU memory":** stop vLLM (see above), or close GPU-heavy apps on Windows.
- **Upload fails in claude.ai:** check that code execution is on and its network access allows
  the `ts.net` address. Claude falls back to a chunked upload (16 MB pieces) by itself if a single
  upload is refused.
- **Logs:** `docker compose logs -f transcriber`.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/pytest
```

The tests use a fake engine and a bundled ffmpeg (`imageio-ffmpeg`), so they run on the Mac
without a GPU.

# Pi stack: user systemd units and the mode switch

The live voice stack on the Pi runs from `~/homelab/tv-voice-edge` as user units:

- `tv-edge`: the edge server (`server/edge_server.py`), port 8765.
- `tv-chat`: llama-server on port 8284. Its model, `--parallel` and `-c` come from the mode file.
- `tv-brain`: llama-server with the 350M brain on port 8282 (two-model mode only).
- `tv-telemetry`: the dashboard (`server/telemetry.py`), port 8770.

Two modes, switched with `stack_mode.sh one|2model|status`:

| | one | 2model |
|---|---|---|
| model servers | one12g alone on tv-chat (4 persona slots) | lfm350c6b on tv-brain + chat12b on tv-chat |
| server code | `app-one-1220` | `app-2model-1220` (the code live until 20 Dec) |
| edge settings | `ONEBRAIN_URL`, `STATEFUL_RULES=0`, `WEB_ANSWER=snippet` | `CHAT_URL`, `STATEFUL_RULES=1` |

`app` and `mode.env` in the stack folder are symlinks that the script points at one mode or the other.
`tv-chat` and `tv-edge` read `mode.env`; the dashboard reads only its `ONE_MODEL` line (`MODE_ENV`).

Install: copy the units to `~/.config/systemd/user/`, the script and the two mode files to the stack folder,
then `systemctl --user daemon-reload` and `./stack_mode.sh one` (or `2model`). Rollback is the other mode.

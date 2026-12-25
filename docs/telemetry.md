# Telemetry page

The telemetry page is a live web page on the server. It shows how fast the assistant answers, what it
heard and did on each turn, and the health of the machine and its services. The code is
`server/telemetry.py`, which uses only the Python standard library, and `server/telemetry.html`. The unit
file is `server/deploy/talking-bad-telemetry.service`.

Open `http://<server-address>:8770`. The screenshots below use made-up demo turns. To make them again:

```sh
python3 tools/demo_turns.py /tmp/demo-turns
cd server && TURN_LOG=/tmp/demo-turns TELEMETRY_PORT=8771 python3 telemetry.py
```

A service counts as up when its health endpoint answers and, if it has a systemd unit, the unit has a
running process. Under `scripts/serve.sh` there are no units, so the health endpoint alone decides.

## Speed

![Telemetry overview: typical time to first audio, a tile for each part, and a bar for each turn](images/telemetry-overview.png)

The headline gives the median time from the end of speech to the first spoken word. A switch selects the
last session, today or all time.

The tiles show:

- first audio, the median;
- the slow tail, the 90th percentile;
- commands and chat replies;
- the time spent in speech-to-text, the brain and an uncached voice;
- the share of turns the rule parser answered without the model;
- silent presses, where the mic was pressed but nobody spoke.

The small number in the corner of each tile is the number of turns it counts.

The bar chart has one bar per turn. Each bar is split into speech-to-text in blue, brain and chat in
yellow, voice in orange, and the rest. The dashed line marks 3 s. Click a bar to jump to its turn.

## Turns

![Telemetry conversations: each turn with what was heard, the reply, the decision and the time](images/telemetry-turns.png)

Turns are grouped into sessions. A gap of 20 minutes starts a new session. Each turn shows:

- the text speech-to-text heard, and the character's reply;
- tags: `rule parser` or `brain` for who decided, the action, such as `open app on YouTube`, and
  `recorded line` when the reply came from the voice cache;
- the time to first audio, with the same colors as the chart;
- a play button for the recording, and a copy button.

The filters are commands, chat, silence, slower than 3 s, and a text search.

"Copy for chat" copies a plain-text summary of a turn or a session. The summary has the heard text, the
reply, the decision, the TV actions, what the brain knew before the turn, the turns before it, the
timings, the models and the recording. Paste it into an issue, or give it to a coding agent to debug the
turn. Each turn has a share link, `#t=REF`, and each session has one, `#s=START`.

## Machine and services

The right column shows each service with its state, CPU and memory: the edge server, the model servers,
the telemetry page and SearXNG. Below that are the busiest other processes and the machine: CPU per
core, temperature, memory, disk, load, network and uptime. "Day by day" shows the median and the slow tail
for each day.

## Settings

Set these in `talking-bad-telemetry.service`:

| Variable | Default | Meaning |
|---|---|---|
| `TELEMETRY_HOST`, `TELEMETRY_PORT` | `0.0.0.0`, 8770 | The address and port the page listens on. |
| `TURN_LOG` | `../turns` | The edge server's turn log folder. |
| `EDGE_URL` | `http://127.0.0.1:8765` | The edge server, for its health check. |
| `BRAIN_URL`, `CHAT_URL` | ports 8282 and 8284 on localhost | The model servers. |
| `ONE_MODEL`, `MODE_ENV` | unset | 1 means the one-model stack, which has no brain server. When unset, the page reads it from the mode file. |
| `SEARXNG_URL` | `http://127.0.0.1:8888` | Optional SearXNG. |
| `TITLE` | "Talking Bad Telemetry" | The page heading. |

Scripts can read the same data:

| Path | Returns |
|---|---|
| `/api/snapshot` | The current metrics. |
| `/api/stream` | Live metrics as Server-Sent Events. |
| `/api/turns` | The recent sessions. |
| `/api/turn?ref=REF` | One turn, found in the whole log. |
| `/api/clip?f=<date>/<name>.wav` | A recording. |

The page has no login, and it shows what was said in your home. Keep port 8770 on your local network.

## Try it without a TV

```sh
cd server
TURN_LOG=<folder with turns.jsonl> TELEMETRY_PORT=8799 python3 telemetry.py
```

Any `turns.jsonl` file written by the edge server works.

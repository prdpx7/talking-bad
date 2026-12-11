# Actions executed by the TV app

## Goal

The server only decides. It returns what to say and a list of actions; the TV app executes them
with its own permissions. The server needs no adb access to the TV and works with any TV that
runs the app.

## Request

`POST /v2/voice`: 16 kHz mono 16-bit PCM body (chunked or Content-Length), plus a header
`X-TV-State` with URL-encoded JSON from the app:

```json
{"apps": [{"package": "com.netflix.ninja", "label": "Netflix"}, ...],
 "foreground": "com.google.android.youtube.tv",
 "volume": 20, "volume_max": 100}
```

## Response

`application/json`:

```json
{"heard": "NAME volume kam kar",
 "persona": "NAME",
 "voice": {"text": "Quieter. Very discreet.", "format": "wav", "audio": "<base64>"},
 "actions": [{"type": "volume", "delta": -5}]}
```

Actions run in order, after the voice starts.

| type | fields | App implementation | Permission |
|---|---|---|---|
| `open_app` | `package` | launch intent for the package (Leanback launcher category first) | none |
| `open_url` | `url`, `package` | `ACTION_VIEW` deep link (YouTube search, Hotstar search page) | none |
| `volume` | `set` or `delta` (0-100 scale) | `AudioManager` on the music stream | none |
| `mute` | `on` (bool) | `AudioManager.adjustStreamVolume` mute/unmute | none |
| `media` | `key`: play, pause | `AudioManager.dispatchMediaKeyEvent` | none |
| `key` | `key`: home, back, up, down, left, right, select; `repeat` | home: intent; back: accessibility global action; moves and select: accessibility focus search and click | accessibility service |
| `type_text` | `text`, optional `package` | accessibility: find the focused or first editable field, set its text | accessibility service |
| `power` | `off` | not available to a normal app; server-side Sony IP Control if configured | n/a |
| `picture` | `brightness` (`set`/`delta`), `mode` | Sony Bravia IP Control from the app (local REST, pre-shared key) | IP Control on |

Unknown action types are ignored by the app and logged, so the server can add types first.

## Server

`brain.plan_actions(decision, apps, state)` turns the brain's decision into the list above, using
the app's state instead of adb. `edge_server.py` and `live_server.py` serve `/v2/voice`; the old
`/voice` (WAV reply, server-side adb) stays until the app has moved.

## Risks

- Focus moves through accessibility work in apps built from standard Android views; apps that draw
  their own UI (Netflix) may ignore them. Fallback if needed: the app talks to the TV's own adb on
  localhost (the server still never does).
- Power off has no app path; it stays a server-side Sony IP Control action or is dropped.

## Status

Server side done: `brain.plan_actions()` and `apps_from_state()`, and `/v2/voice` in
`server/edge_server.py`. Next: the app sends `X-TV-State`, executes actions (executor plus an
accessibility service for back, focus moves, clicks and typing), and runs actions before the voice.

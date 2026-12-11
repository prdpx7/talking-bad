# Home tools

## Goal

The assistant controls more than the TV, and new devices can be added without a new model.

## Design

`TOOLS` in `voice/teacher/live_server.py` maps a group name to its actions and one prompt
line. The prompt lists the enabled groups (config `tools`, default the TV groups). The JSON
schema allows only their actions plus `chat`. The brain is trained on random tool lists, so it
reads the list instead of memorizing it.

| Group | Actions | Executor |
|---|---|---|
| apps, search, volume, nav, playback | TV control | adb (built) |
| web | `web_search` | SearXNG (built) |
| tv_picture | `brightness_up`, `brightness_down`, `brightness_set`, `picture_mode` | Sony Bravia IP Control (needs it enabled on the TV with a pre-shared key) |
| media | `request_movie` | Seerr API (the same service the Starfish TV app uses) |
| computer | `pi_status`, `herdr_open`, `claude_start` | Fixed scripts on the home server over ssh |
| lights, ac, fan | on, off, set level | No hardware yet |
| timer | `timer_set` | Server-side timer that speaks on the TV |

Phrasing notes from the user: "light kam/band kar", "roshni kam kar" and "TV bahut chamak raha"
mean TV brightness down. "Roshni badhao" means brightness up. Plain "light" stays with the TV
unless a room is named.

## Safety

- Voice only triggers fixed actions with typed arguments (a title, a number, a room).
- No action builds a shell command or a prompt from transcribed text. `claude_start` starts the
  agent; it never sends it the user's words.
- Destructive actions (delete, power off other machines) are not tools.

## Test

Gold rows per group, plus rows where the group is not enabled and the answer is chat.

## Status

Groups, prompt lines, training templates and test rows exist. Executors to write:
brightness, request_movie, computer, timer.

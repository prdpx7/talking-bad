# Breaking Bad character pack

Jesse, Walter, Heisenberg and Saul, as they run at home with this project: names and the ways speech-to-text
mishears them, persona prompts, chat examples, spoken lines for every action, greetings, recommendation lead-ins
and jokes.

Fan-made and non-commercial. Not affiliated with or endorsed by Sony Pictures Television or AMC. All lines
are written for this project; a few catchphrases are the characters' own.

No voices are included. Each persona's `piper` path points at a Piper voice you train yourself, and lines can be
pre-rendered with a teacher voice (`voice/teacher/render_lines.py`). Only train on recordings you have the right
to use, and do not publish voice models of real actors.

Use it:

```sh
cp characters/breaking-bad/personas.toml data/personas.toml   # or set TV_CONFIG to this file
```

Set `search_url` to your SearXNG and `subscriptions` to the services you pay for.

# Setup

This guide sets up the voice server, its models, the TV app and the telemetry page. The server runs on a
Raspberry Pi 5 or on any Linux computer. To train your own models, see `docs/training.md`.

To try it first, the README's quick start runs everything from the checkout with `scripts/serve.sh`.
This guide sets up a server that starts on boot with systemd user units.

Each step ends with a check. Do not go on until the check passes.

## What you need

| Item | Notes |
|---|---|
| Google TV or Android TV | Tested on a Sony Google TV with Android TV 12. Step 5 turns on network debugging. |
| Server | Raspberry Pi 5 with 16 GB and Raspberry Pi OS, which is Debian 13. It must be on the same network as the TV. Any Linux x86 or ARM computer with 8 GB of RAM or more also works. |
| Your computer | Linux or macOS with `adb`, a JDK 17 or newer, and the Android SDK command-line tools: `build-tools` and one `platforms;android-NN`. It builds and installs the TV app. |
| GPU computer | Optional. You need it only to train models. Tested on an RTX 5090. |
| SearXNG | Optional. Your own instance answers web questions. Without it, web questions get a "can't look that up" reply. |

## 1. Get the code onto the server

The unit files in `server/deploy/` expect the stack folder `~/homelab/tv-voice-edge`. Use that folder, or
change the paths in the unit files.

```sh
# on the server
sudo apt install -y git cmake ninja-build build-essential python3-venv curl
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv, the Python package manager
git clone https://github.com/prdpx7/talking-bad.git ~/talking-bad
mkdir -p ~/homelab/tv-voice-edge/{models/brain,models/vad,voices,turns,voice-cache,slots}
cp -r ~/talking-bad/server ~/homelab/tv-voice-edge/app
cd ~/homelab/tv-voice-edge
uv venv .venv && uv pip install --python .venv -r app/requirements-edge.txt
```

Check: `.venv/bin/python -c "import onnxruntime, tokenizers, piper_tts, numpy; print('ok')"` prints `ok`.

## 2. Build llama.cpp

The language model runs in `llama-server`. Build it for the server's CPU:

```sh
cd ~/homelab/tv-voice-edge
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama-server -j4      # about 10 minutes on a Pi 5
```

Check: `llama.cpp/build/bin/llama-server --version` prints a version.

## 3. Models

The repository has no model files. `scripts/download.sh` gets them from Hugging Face. It needs the
Hugging Face CLI: `uv tool install huggingface_hub`.

```sh
cd ~/talking-bad && scripts/download.sh            # writes models/ and voices/ in the checkout
cp -r models voices ~/homelab/tv-voice-edge/
```

| File or folder | What it is | Source |
|---|---|---|
| `models/brain/talking-bad-brain-1.2b-q4_0.gguf` | The brain. One small LLM writes the action and the character's reply. | `prdpx7/talking-bad-brain-lfm2.5-1.2b-gguf`. Or train your own: "Brain" in `docs/training.md`. |
| `models/moon-live/` | Speech-to-text: Moonshine in ONNX (`encoder.onnx`, `decoder.onnx`, `tokenizer.json`). | `prdpx7/talking-bad-stt-moonshine-base-onnx`, stock Moonshine base. Fine-tune it on your turns: `docs/improve.md`. |
| `models/vad/silero_vad.onnx` | The speech check. It tells whether a clip has speech. | Silero VAD v6.2.1 from GitHub. |
| `voices/<persona>.onnx` and `.onnx.json` | The character voices, made with Piper. | Stock `en_US-lessac-medium` from `rhasspy/piper-voices`, copied for Max and Ada. Train your own: "Character voices" in `docs/training.md`. |
| `voice-cache/` | Optional. Fixed lines such as "YouTube, coming up.", rendered ahead of time in the character voices. | `train/voice/render_lines.py` on the GPU computer, then copy `data/voice-cache/` here. |

`BRAIN_REV` and `STT_REV` pick another release (Hugging Face tags `v1`, `v2`, ...).
`BRAIN_FILE=talking-bad-brain-1.2b-q8_0.gguf` gets the larger brain.

Check: `scripts/serve.sh check` prints `all models present`.

## 4. Characters and the server units

```sh
cd ~/homelab/tv-voice-edge
cp app/personas.example.toml personas.toml      # or copy a pack from ~/talking-bad/characters/
```

Edit these fields in `personas.toml`:

- the character names;
- `piper`, the voice file of each character, such as `voices/<persona>.onnx`;
- `search_url`, the address of your SearXNG, or `""` to turn web search off;
- `subscriptions`, the streaming services you pay for.

Install the unit files and select the one-model mode:

```sh
cp app/deploy/tv-edge.service app/deploy/tv-chat.service app/deploy/tv-telemetry.service ~/.config/systemd/user/
cp app/deploy/stack_mode.sh app/deploy/mode-one.env app/deploy/mode-2model.env .
sed -i 's|one12g-Q4_0.gguf|talking-bad-brain-1.2b-q4_0.gguf|' mode-one.env    # the brain file from step 3
mv app app-one-1220                            # stack_mode.sh links "app" to this folder
loginctl enable-linger "$USER"                 # keeps user units running when nobody is logged in
systemctl --user daemon-reload
systemctl --user enable tv-chat tv-edge tv-telemetry
./stack_mode.sh one                            # links app and mode.env, then starts the units
```

`./stack_mode.sh status` shows the mode. `server/deploy/README.md` explains the two modes.

Check:

```sh
systemctl --user is-active tv-chat tv-edge tv-telemetry      # prints "active" three times
curl -s http://127.0.0.1:8765/health                         # prints "ok"
curl -s http://127.0.0.1:8765/models                         # lists the models the edge server loaded
journalctl --user -u tv-edge -n 30                           # shows an "early speech-to-text" line and no errors
```

The first start of `tv-chat` loads the model. Wait about a minute.

### Edge server settings

Set these in the `Environment=` line of `tv-edge.service`, or in `mode.env`:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | 8765 | The HTTP port the TV app connects to. |
| `TV_CONFIG` | `personas.toml` | The characters and options file. |
| `MOONSHINE` | unset | The Moonshine ONNX folder. When unset, a whisper.cpp server at `WHISPER_URL` does speech-to-text. |
| `WHISPER_URL` | `http://127.0.0.1:8181` | The whisper.cpp server. Used only when `MOONSHINE` is unset. |
| `VAD` | unset | The Silero VAD model. When unset, the speech check is off. |
| `ONEBRAIN_URL` | unset | The llama-server that runs the brain. The live mode sets it. |
| `CHAT_URL`, `LLM_URL` | unset | The older two-model mode. See `server/deploy/README.md`. |
| `STATEFUL_RULES` | 1 | Server-side follow-up corrections. The one-model mode sets 0. |
| `WEB_ANSWER` | unset | `snippet` answers web questions from the top search result. |
| `EARLY_STT` | 0 | Seconds of quiet after speech before speech-to-text starts early. The live server uses 0.3. |
| `EARLY_STT_PAD` | 0.8 | Seconds of silence added to the end of the early clip. |
| `TURN_LOG` | `turns` | The folder for `turns.jsonl` and the recordings. |
| `VOICE_CACHE` | `voice-cache` | The folder of fixed lines. |
| `WHERE_CACHE`, `WHERE_COUNTRY` | unset | The cache file and country for JustWatch title lookups. |
| `INDIAN_TITLES` | `indian-titles.json` | Optional. Titles the English voices do not suggest unless asked. |
| `TEST_HOOKS` | 0 | 1 adds typed input and `/test/reset` for benchmarks. Never set it on the live server. |

## 5. The TV app

On the TV, open Settings > System > About and press "Android TV OS build" 7 times. This unlocks the
developer options. Then open Settings > System > Developer options and turn on "USB debugging" and
"Network debugging". Write down the TV's address from Settings > Network.

On your computer:

```sh
adb connect <tv-address>:5555            # accept the prompt on the TV the first time
android/build.sh assistant               # builds the APK with the SDK tools, without Gradle
tools/tv-assistant.sh install            # installs the app and gives it the microphone
tools/tv-assistant.sh server http://<server-address>:8765
tools/tv-assistant.sh enable             # saves the current assistant, then makes this app the assistant
tools/tv-assistant.sh status             # shows the assistant settings
```

On Sony TVs, the assistant can also change brightness and picture mode and turn the TV off. To allow this, open Settings > Network
> IP control > Authentication, select "Normal and Pre-Shared Key" and set a key. Then run
`tools/tv-assistant.sh psk <key>`.

Check: press the mic button on the remote and say "<character name>, open YouTube". A small pill shows on
screen, the character answers, and YouTube opens. The turn also shows on the telemetry page.

The app also has a screen in the TV's apps row. Open Talking Bad there to choose what the mic button
opens, Talking Bad or Google Assistant, with the arrows and OK.

![The Talking Bad app screen on the TV](images/tv-app.png)

To give the button back to Google Assistant, run `tools/tv-assistant.sh restore`.

## 6. Telemetry

Open `http://<server-address>:8770` in a browser. `docs/telemetry.md` explains the page.

## Troubleshooting

| Problem | What to check |
|---|---|
| The mic button opens Google Assistant | Run `tools/tv-assistant.sh status`, then `enable` again. Some TV updates reset the assistant. |
| The pill shows but nothing answers | Run `curl http://<server-address>:8765/health` from your computer. Check the server's firewall and the URL you set with `tools/tv-assistant.sh server`. |
| Every turn gets "say again" | The speech check found no speech. Listen to the recording in `turns/`. Check the `VAD` path. |
| The assistant hears the wrong words | This is a speech-to-text error. The telemetry page shows the heard text. Fine-tune on your own voice, as in `docs/training.md`. |
| Replies take over 3 s | `tv-chat` is busy or the server is swapping. Run `free -h` and `journalctl --user -u tv-chat`. Use a Q4_0 model on the Pi. |
| `adb connect` is refused | On some TVs, network debugging turns off after a restart. Turn it on again. |
| A unit file changed | Run `systemctl --user daemon-reload && systemctl --user restart tv-edge`. |

The edge server log: `journalctl --user -u tv-edge -f`. Each turn is one line in `turns/turns.jsonl`, and
its recording is in the same folder.

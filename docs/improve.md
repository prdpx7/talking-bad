# Improve it with real use

The models on Hugging Face are a starting point. The assistant gets better when it learns from your own
turns: your voices, your room, your characters' names and the way your household mixes Hindi and English.
On the author's TV, fine-tuning speech-to-text on real turns took the word error rate on 99 live clips
from 35.7% (stock Moonshine base) to 22.2%.

There are two loops. Speech-to-text runs on its own every night. The brain loop finds failed turns
for you, and you train on them when there are enough.

## What the server records

Every turn goes to the edge server's `TURN_LOG` folder (`turns/` with `scripts/serve.sh`):
`turns.jsonl` has one line per turn (what was heard, the action, the reply, the timings), and a folder
per day has the recordings, about 100 KB a turn. The telemetry page reads the same folder. Nothing leaves
your network.

## 1. Make your test sets first

A model is kept only when it beats the current one on fixed test sets, so make them before you train.
Never train on them: every data builder skips their clips and sentences.

| Set | What it is | How to make it |
|---|---|---|
| `data/testset/real.jsonl` | Real turns with your own transcripts | Record prompts with labels: `python3 tools/make_prompts.py --n 300 > data/collect/prompts.jsonl`, then read them out on the server's `/collect` page (`COLLECT_DIR`). Local words come from `data/collect/vocab.toml`. |
| `data/testset/live.jsonl` | Clips from normal use, transcribed by you | Pick about 100 turns from `turns/`, write what was said. `tools/review_server.py` plays clips on a phone. |
| `data/testset/hinglish.jsonl` | Held-out Hinglish sentences | `cd train && uv run stt/make_heldout.py --n 150` (synthetic, GPU). |

Each line is `{"clip": "<path to wav>", "text": "<what was said>"}`. Copy the clips you use into
`data/testset/` so the turn log can be cleaned without breaking the sets.

## 2. Speech-to-text: the nightly loop

`loop/nightly.sh` runs `train/stt/loop_stt.py` on the GPU computer. Each night it:

1. copies the server's turn log into `data/turns/` (rsync over ssh);
2. keeps real use (turns at least 4 s apart; benchmark replays come faster) and leaves out test-set clips;
3. labels each new turn with Whisper large-v3-turbo, prompted with your characters' and apps' names
   (`speech_prompt` in `data/personas.toml`). Your own transcripts in `data/speech/human-labels.jsonl`
   replace Whisper's;
4. adds the new turns to `data/speech/manifest.jsonl`, with 2 augmented copies each;
5. with at least 20 new turns, fine-tunes the live model for 2 epochs on the whole manifest;
6. keeps the new model only if the real-turn error rate and the name accuracy are no worse, one of them is
   better, and Hinglish is at most 1 point worse;
7. exports it to ONNX, copies it to the server, points `models/moon-live` at it and restarts the edge
   server after 10 quiet minutes. The previous model stays on the server for rollback.

The report for each night is `data/loop/<date>.md`.

Set up the loop on the GPU computer:

```sh
cat > data/local.env <<'EOF'
PI_HOST=<user>@<server-address>     # ssh target of the server
PI_DIR=<stack folder on the server, relative to its home>
EOF
cd train && uv sync                 # the training environment (CUDA)
cd .. && loop/nightly.sh            # one run now; read data/loop/<date>.md
```

Run it every night with a systemd user timer: copy `loop/tv-voice-nightly.service` and
`loop/tv-voice-nightly.timer` to `~/.config/systemd/user/`, set the checkout path in the service (default `~/talking-bad`), then
`systemctl --user enable --now tv-voice-nightly.timer`.

**Current limit:** the loop fine-tunes a PyTorch checkpoint in `data/speech/models/<name>`, named in
`data/speech/LIVE.txt`, and it needs `data/speech/manifest.jsonl` to exist. The Hugging Face download is
the ONNX export only. To start from it, train a first model with "Speech-to-text" in `docs/training.md`
(`make_corpus.py`, `make_realuse.py`, `train_moonshine.py`), then write its name to `LIVE.txt`.
Making the loop start from the stock model by itself is planned.

## 3. The brain: find failed turns, then train on them

The brain does not retrain every night: a brain run takes longer and needs a look at what failed.

1. Find failed turns, with no hand labels:

   ```sh
   cd train && uv run ../loop/mine_turns.py ../data/turns --llm http://127.0.0.1:8383/v1
   ```

   It needs a llama-server on port 8383 with the deployed brain. Whisper writes a reference transcript of
   each turn; the brain is replayed on what the server heard and on Whisper's text; different decisions
   mean speech-to-text caused a wrong action. It also flags turns where the user repeats themself or says
   "no", "stop" or "wrong" right after. The output is `data/turns/report.md` and `mined.jsonl`.
2. Read the report. Speech-to-text failures go to the loop above. Brain failures that repeat become a
   family of training rows: `cd train && uv run brain/make_gap_rows.py --out gap-rows-<date>.jsonl
   --families <name>` writes them with a teacher LLM and checks them against the gold labels.
3. Train a new run with a new name: "Brain" in `docs/training.md`, with the new rows as `--extra`.
4. Gate it on a test server with `bench/tvbench.py`, and deploy it only if it is no worse than the live
   brain on every suite.

## Rules that keep it honest

- Give every run a new name and keep its results; compare with the live model on the same sets.
- Report speech-to-text and brain errors apart: `bench/tvbench.py --oracle` replaces the audio with your
  transcripts, so a misheard word is not blamed on the brain.
- Do not label generated data by ear. Check it with a strong model (Whisper against the text a TTS was
  given), and listen only to your own recordings when the automatic checks disagree.

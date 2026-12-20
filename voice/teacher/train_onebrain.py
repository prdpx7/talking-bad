"""Fine-tunes the one-model brain (docs/specs/one-model-brain.md) on whole evenings.

Data:
- data/brain/evenings.jsonl (make_evenings.py): teacher-written evenings, checked against gold. A turn with
  "heard" (noisy_turns.py) gives the model the speech-to-text version of the user's line; the answer stays gold.
- Command chains: 3 to 8 labelled commands from data/brain/train-compact-v5.jsonl, each answered with one of the
  persona's own spoken lines, so actions stay sharp on short, plain commands.

Each evening becomes one chat: server/onebrain.py system prompt (with a random set of installed apps), then
user turns with the TV state and assistant turns "JSON action line + spoken reply". Loss on assistant turns only.
LoRA on all linear layers, then merged and exported to GGUF.

Run with the Unsloth environment:
  ~/.unsloth/studio/unsloth_studio/bin/python train_onebrain.py --model PATH_OR_HF_ID --out NAME
Output: data/brain/models/<NAME>/ (merged weights) and data/brain/models/<NAME>-{BF16,Q8_0,Q4_0}.gguf
"""

import argparse
import json
import random
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(REPO / "server")]
import brain  # noqa: E402
import onebrain
from edge_server import POWER_OFF  # noqa: E402  (the same off-word check the server applies)  # noqa: E402

DATA = REPO / "data" / "brain"
LLAMA_CPP = Path.home() / ".unsloth" / "llama.cpp"
ALL_APPS = sorted(set(brain.APP_NAMES.values()))


def household_apps(rng: random.Random, needed: set[str]) -> list[str]:
    core = {"Netflix", "YouTube", "Prime Video", "JioHotstar"}
    extra = rng.sample([a for a in ALL_APPS if a not in core], rng.randint(2, 8))
    return sorted(core | set(extra) | {a for a in needed if a in brain.APP_NAMES.values()})


_GOLD: dict[str, dict] = {}
CHAINS_FILE = ["train-compact-v5.jsonl"]  # --chains-file (train-compact-v5s.jsonl: scrub_labels.py)


def gold_for(text: str) -> dict | None:
    """The labelled decision for a command utterance (train-compact-v5), to relabel turns generated when the TV
    could not do that action yet (brightness): their gold action is known."""
    if not _GOLD:
        for line in open(DATA / CHAINS_FILE[0]):
            r = json.loads(line)
            d = json.loads(r["assistant"])
            _GOLD[r["utterance"]] = {k: d[k] for k in ("action", "app", "level", "query") if d.get(k)}
    return _GOLD.get(text)


_MIND: list = []  # a Brain, only for pick_persona


def strip_name(text: str) -> str:
    """What the edge server gives the model: the text without the persona's name (brain.pick_persona)."""
    if not _MIND:
        cfg = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))
        _MIND.append(brain.Brain(cfg, ""))
    return _MIND[0].pick_persona(text)[1]


def to_chat(persona: dict, turns: list[dict], rng: random.Random) -> list[dict]:
    turns = [dict(t) for t in turns]
    for t in turns:
        t["user"] = strip_name(t["user"])
        if t.get("heard"):  # noisy_turns.py: what speech-to-text made of the line; the gold stays the same
            t["heard"] = strip_name(t["heard"])
    for t in turns:
        g = gold_for(t["user"]) if t.get("kind") == "cannot" else None
        if g and g["action"] in onebrain.ACTIONS:
            t["decision"] = g
            t["say"] = rng.choice(persona.get("lines", {}).get("nav") or ["Done."])
    needed = {t["decision"].get("app", "") for t in turns}
    msgs = [{"role": "system", "content": onebrain.system(persona, household_apps(rng, needed))}]
    state = {"screen": rng.choice(["home screen"] * 3 + ["Netflix", "YouTube", "JioHotstar"]),
             "volume": rng.choice([10, 15, 20, 25, 30])}
    for t in turns:
        if t.get("state"):  # the screen this turn needs (cold "play it": idle -> ask, paused -> play)
            state = {"screen": t["state"].get("screen", "home screen"), "volume": state.get("volume"),
                     "media": t["state"].get("media") or {}}
        msgs.append({"role": "user", "content": onebrain.user(t.get("heard") or t["user"], state)})
        msgs.append({"role": "assistant", "content": onebrain.answer(t["decision"], t["say"])})
        state = onebrain.next_state(state, t["decision"])
    return msgs


SEEK = [  # (utterance, decision): media control the fast parser may miss, so the model learns it too
    ("skip ahead {m} minutes", {"action": "seek", "level": "{s}"}), ("{m} minute aage karo", {"action": "seek", "level": "{s}"}),
    ("go back {m} minutes", {"action": "seek", "level": "-{s}"}), ("thoda peeche karo, {m} minute", {"action": "seek", "level": "-{s}"}),
    ("jump forward {m} min and play", {"action": "seek", "level": "{s}", "query": "play"}),
    ("{m} minute aage le jao aur chalao", {"action": "seek", "level": "{s}", "query": "play"}),
    ("go to {m} minutes", {"action": "seek_to", "level": "{s}"}), ("start it from the beginning", {"action": "seek_to", "query": "play"}),
    ("shuru se lagao", {"action": "seek_to", "query": "play"}), ("rewind a bit", {"action": "seek", "level": "-30"}),
    ("skip this part", {"action": "seek", "level": "30"}), ("next episode please", {"action": "next"}),
    ("agla episode lagao", {"action": "next"}), ("pichla episode chalao", {"action": "previous"}),
    ("play the previous episode", {"action": "previous"}), ("skip the intro", {"action": "skip_intro"}),
    ("intro skip karo", {"action": "skip_intro"}), ("stop the movie", {"action": "stop"}),
    ("band karo isko", {"action": "stop"}), ("pause for a sec", {"action": "pause"}), ("chalu karo wapas", {"action": "play"}),
]


def seek_rows(rng: random.Random, n: int) -> list[tuple[str, dict]]:
    out = []
    for _ in range(n):
        text, d = rng.choice(SEEK)
        m = rng.choice([1, 2, 5, 10, 15, 20, 30])
        d = {k: (int(v.format(s=m * 60)) if k == "level" else v) for k, v in d.items()}
        out.append((text.format(m=m), d))
    return out


def command_chains(personas: dict, n: int, rng: random.Random) -> list[list[dict]]:
    rows = []
    for line in open(DATA / CHAINS_FILE[0]):
        r = json.loads(line)
        d = json.loads(r["assistant"])
        if d.get("action") in onebrain.ACTIONS and d["action"] not in ("chat", "web_search") and not (
                d["action"] == "power_off" and not POWER_OFF.search(r["utterance"].lower())):  # the server blocks these
            rows.append((r["utterance"], {k: d[k] for k in ("action", "app", "level", "query") if d.get(k)}))
    rows += seek_rows(rng, max(300, len(rows) // 10))
    key = {"open_app": "open_app", "search": "search", "select": "nav", "up": "nav", "down": "nav", "left": "nav",
           "right": "nav"}
    cannot = []  # commands for devices this home does not have: the answer is chat ("can't do that")
    for line in open(DATA / CHAINS_FILE[0]):
        r = json.loads(line)
        if json.loads(r["assistant"]).get("action") not in onebrain.ACTIONS:
            cannot.append((r["utterance"], {"action": "chat"}))
    chats = []
    for _ in range(n):
        pid = rng.choice(list(personas))
        lines = personas[pid].get("lines", {})
        turns = []
        picked = rng.sample(rows, rng.randint(3, 8)) + ([rng.choice(cannot)] if rng.random() < 0.6 else [])
        rng.shuffle(picked)
        for text, d in picked:
            if d["action"] == "chat":
                turns.append({"user": text, "decision": d, "say": rng.choice(lines.get("unknown") or ["I can't do that."])})
                continue
            options = lines.get(key.get(d["action"], d["action"])) or lines.get("nav") or ["Done."]
            say = rng.choice(options).format(app=d.get("app", ""), query=d.get("query", ""), level=d.get("level", ""))
            turns.append({"user": text, "decision": d, "say": say})
        chats.append(to_chat(personas[pid], turns, rng))
    return chats


def render(tok, msgs, gen=False) -> str:
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=False)


def encode(tok, msgs: list[dict], max_len: int) -> dict | None:
    """input_ids and labels, labels -100 outside assistant replies."""
    ids, labels = [], []
    done = ""
    train = [m.get("train", True) for m in msgs]  # chat-model data: only replies to chat turns are trained
    msgs = [{k: v for k, v in m.items() if k != "train"} for m in msgs]
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        before = render(tok, msgs[:k], gen=True)
        after = render(tok, msgs[:k + 1])
        assert before.startswith(done) and after.startswith(before), "chat template is not append-only"
        ctx = tok(before[len(done):], add_special_tokens=False)["input_ids"]
        rep = tok(after[len(before):], add_special_tokens=False)["input_ids"]
        ids += ctx + rep
        labels += [-100] * len(ctx) + (rep if train[k] else [-100] * len(rep))
        done = after
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--tokens-per-step", type=int, default=65536)
    ap.add_argument("--micro-tokens", type=int, default=1, help="padded tokens per forward pass (1: one sequence)")
    ap.add_argument("--no-checkpointing", action="store_true", help="faster, more memory")
    ap.add_argument("--chains", type=int, default=3000)
    ap.add_argument("--chains-file", default="train-compact-v5.jsonl", help="command rows for the chains (data/brain)")
    ap.add_argument("--base", default="evenings.jsonl", help="the general evenings file in data/brain "
                    "(evenings-clean-1220.jsonl: clean_evenings.py)")
    ap.add_argument("--limit", type=int, default=0, help="use only this many evenings (smoke test)")
    ap.add_argument("--extra", nargs="*", default=[], help="more files in data/brain in evenings format "
                    "(e.g. chat-gaps-1219.jsonl from make_chat_gaps.py)")
    ap.add_argument("--chat-model", action="store_true",
                    help="train the chat model (server/chat.py format, chat replies only; voice/teacher/chat_data.py)")
    a = ap.parse_args()
    if (DATA / "models" / a.out).exists() and a.out != "smoke12":
        sys.exit(f"data/brain/models/{a.out} exists: every trained model is kept, pick a new name")

    import torch
    import peft.tuners.lora.model as lora_model
    from peft import LoraConfig, get_peft_model
    lora_model.dispatch_torchao = lambda *a, **k: None  # torchao in this env breaks peft's import; not used
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(0)
    personas = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))["persona"]
    CHAINS_FILE[0] = a.chains_file
    evs = [json.loads(l) for l in open(DATA / a.base)]
    if a.limit:
        evs = evs[:a.limit]
    for name in a.extra:
        evs += [json.loads(l) for l in open(DATA / name)]
    if a.chat_model:
        import chat_data
        chats = chat_data.build(evs, personas, strip_name)
    else:
        chats = [to_chat(personas[e["persona"]], e["turns"], rng) for e in evs]
        chats += command_chains(personas, a.chains if not a.limit else 20, rng)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    data = [x for x in (encode(tok, c, a.max_len) for c in chats) if x]
    print(f"{len(evs)} evenings + chains -> {len(data)} chats, "
          f"{sum(len(d['input_ids']) for d in data)} tokens, "
          f"{sum(sum(1 for l in d['labels'] if l != -100) for d in data)} trained", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).cuda()
    if not a.no_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    targets = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)} - {"lm_head"})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, target_modules=targets,
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps_per_epoch = max(1, sum(len(d["input_ids"]) for d in data) // a.tokens_per_step)
    total = int(steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * max(0.0, 1 - s / max(1, total)))
    model.train()
    base = model.get_base_model()
    body, head = base.model, base.lm_head  # decoder and output layer (LoRA is inside the decoder)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def micro_batches(batch: list[dict]):
        """Similar lengths together, padded on the right, at most --micro-tokens padded tokens each."""
        batch = sorted(batch, key=lambda d: len(d["input_ids"]))
        mb = []
        for d in batch:
            if mb and (len(mb) + 1) * len(d["input_ids"]) > a.micro_tokens:
                yield mb
                mb = []
            mb.append(d)
        if mb:
            yield mb

    def run(mb: list[dict], n_lab: int) -> float:
        n = max(len(d["input_ids"]) for d in mb)
        ids = torch.full((len(mb), n), pad, dtype=torch.long)
        att = torch.zeros((len(mb), n), dtype=torch.long)
        lab = torch.full((len(mb), n), -100, dtype=torch.long)
        for i, d in enumerate(mb):
            k = len(d["input_ids"])
            ids[i, :k], att[i, :k], lab[i, :k] = torch.tensor(d["input_ids"]), 1, torch.tensor(d["labels"])
        ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
        # one sequence: no mask, so attention and the conv layers take their fast causal path
        h = body(input_ids=ids, attention_mask=att if len(mb) > 1 else None).last_hidden_state[:, :-1]
        target = lab[:, 1:]
        sel = target != -100  # the output layer and loss only where a reply token is predicted (~1/5 of tokens)
        logits = head(h[sel]).float()
        loss = torch.nn.functional.cross_entropy(logits, target[sel], reduction="sum")
        (loss / n_lab).backward()
        return loss.item()

    step = 0
    t0 = time.time()
    while step < total:
        random.Random(step).shuffle(data)
        batch, ntok = [], 0
        for d in data:
            batch.append(d)
            ntok += len(d["input_ids"])
            if ntok < a.tokens_per_step:
                continue
            n_lab = sum(sum(1 for l in b["labels"][1:] if l != -100) for b in batch)
            loss_sum = sum(run(mb, n_lab) for mb in micro_batches(batch))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            print(f"step {step}/{total} loss {loss_sum / n_lab:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{ntok * step / (time.time() - t0):.0f} tok/s", flush=True)
            batch, ntok = [], 0
            if step >= total:
                break

    out = DATA / "models" / a.out
    model = model.merge_and_unload()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    for f in Path(a.model).glob("*.py") if Path(a.model).exists() else []:  # custom model code for the converter
        (out / f.name).write_bytes(f.read_bytes())
    py = sys.executable
    bf16 = DATA / "models" / f"{a.out}-BF16.gguf"
    subprocess.run([py, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(out), "--outfile", str(bf16),
                    "--outtype", "bf16"], check=True)
    for q in ("Q8_0", "Q4_0", "Q4_K_M"):
        subprocess.run([str(LLAMA_CPP / "build" / "bin" / "llama-quantize"), str(bf16),
                        str(DATA / "models" / f"{a.out}-{q}.gguf"), q], check=True)
    print("done", out)


if __name__ == "__main__":
    main()

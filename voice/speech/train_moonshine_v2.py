"""Full fine-tune of Moonshine Streaming (v2) with the recipe that made the live v1 model (train_moonshine.py).

Differences from moonshine_voice.lora: no English replay, batch 32, warmup + cosine decay, household recordings
repeated (default 3x), and a checkpoint after every epoch. Nothing is picked by dev loss: score each epoch with
the speech gate (data/bench/stt-1221/v2_zeroshot.py + gate_v2.py) and keep the best one by error rate.

Loss alignment follows moonshine_voice.lora: tokens are [BOS] + text + [EOS], fed as decoder_input_ids, and the
loss compares logits[:, :-1] with tokens[:, 1:] (passing labels= would shift them twice).

Run (voice/moonv2 environment, GPU):
  cd voice/moonv2 && .venv/bin/python ../speech/train_moonshine_v2.py --out v2s-v1r --epochs 6
Check the code path on CPU first (2 steps, batch 2, nothing saved):
  .venv/bin/python ../speech/train_moonshine_v2.py --out smoke --smoke
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent.parent
DATA = REPO / "data" / "speech"
BOS, EOS, PAD = 1, 2, 0
STRIDE = 80  # the streaming frontend needs the audio length padded to a multiple of 80 samples
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="moonshine-ai/moonshine-streaming-small")
    ap.add_argument("--manifest", default=str(DATA / "manifest-v2probe.jsonl"))
    ap.add_argument("--out", required=True, help="run name: checkpoints go to voice/moonv2/runs/<out>/ep<N>")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of all steps")
    ap.add_argument("--household-weight", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smoke", action="store_true", help="CPU, 2 steps of batch 2, no checkpoint")
    args = ap.parse_args()

    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    with open(args.manifest) as f:
        rows = [json.loads(x) for x in f]
    rows = [r for r in rows if r["text"].strip()]
    rows += [r for r in rows if r["source"].startswith("household")] * (args.household_weight - 1)
    random.Random(args.seed).shuffle(rows)
    print(f"{len(rows)} training clips per epoch ({args.manifest})", flush=True)

    device = "cpu" if args.smoke else "cuda"
    batch = 2 if args.smoke else args.batch
    proc = AutoProcessor.from_pretrained(args.model)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32).to(device)

    class Clips(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            a, rate = sf.read(DATA / r["audio"], dtype="float32")
            assert rate == SR, r["audio"]
            a = a if a.ndim == 1 else a.mean(1)
            return a[: SR * 15], [BOS] + proc.tokenizer(r["text"], add_special_tokens=False)["input_ids"] + [EOS]

    def collate(items):
        width = int(math.ceil(max(len(a) for a, _ in items) / STRIDE) * STRIDE)
        src = torch.zeros(len(items), width)
        mask = torch.zeros(len(items), width, dtype=torch.long)
        dst = torch.full((len(items), max(len(t) for _, t in items)), PAD, dtype=torch.long)
        for i, (a, t) in enumerate(items):
            src[i, : len(a)] = torch.from_numpy(a)
            mask[i, : len(a)] = 1
            dst[i, : len(t)] = torch.tensor(t)
        return src, mask, dst

    loader = torch.utils.data.DataLoader(Clips(), batch_size=batch, shuffle=True, collate_fn=collate, drop_last=True,
                                         num_workers=0 if args.smoke else 4,
                                         generator=torch.Generator().manual_seed(args.seed))
    total = 2 if args.smoke else args.epochs * len(loader)
    warm = max(1, int(total * args.warmup))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = device == "cuda"
    out_dir = REPO / "voice" / "moonv2" / "runs" / args.out
    print(f"{total} steps ({len(loader)} per epoch), batch {batch}, peak lr {args.lr:g}, warmup {warm}", flush=True)

    step, started = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run = []
        for src, mask, dst in loader:
            src, mask, dst = src.to(device), mask.to(device), dst.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model(input_values=src, attention_mask=mask, decoder_input_ids=dst, use_cache=False)
            loss = F.cross_entropy(out.logits[:, :-1].float().transpose(1, 2), dst[:, 1:], ignore_index=PAD)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run.append(loss.item())
            if args.smoke:
                print(f"  smoke step {step} loss {float(loss):.4f}", flush=True)
                if step >= total:
                    print("smoke ok")
                    return
            elif step % 50 == 0:
                print(f"  step {step}/{total}  loss {np.mean(run[-50:]):.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"({step / (time.time() - started):.1f} steps/s)", flush=True)
        ck = out_dir / f"ep{epoch}"
        model.save_pretrained(ck)
        proc.save_pretrained(ck)
        print(f"epoch {epoch}: mean loss {np.mean(run):.4f}, saved {ck}", flush=True)


if __name__ == "__main__":
    main()

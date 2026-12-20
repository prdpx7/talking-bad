"""Fine-tunes Moonshine (fast, variable-length speech-to-text) on data/speech/manifest.jsonl.

Moonshine encodes only the audio that is there, so on a Pi CPU it is several times faster than
Whisper, which always pays for a 30 s window. Full fine-tune (tiny 27M, base 61M parameters).
Household clips of --holdout stay out of training so their score stays honest.

Run (teacher environment):
  cd voice/teacher && uv run ../speech/train_moonshine.py --model UsefulSensors/moonshine-base --out moon-base
Output: data/speech/models/<out>/ (model + processor). Score with eval_voice.py --stt moonshine:<out>.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "speech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="UsefulSensors/moonshine-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint of this --out run")
    ap.add_argument("--holdout", default="", help="household recording to keep out of training, e.g. rec1")
    ap.add_argument("--household-weight", type=int, default=3)
    ap.add_argument("--boost", default="", help="regex: rows whose text matches it are repeated (e.g. the names the "
                                                "speech must not lose)")
    ap.add_argument("--boost-weight", type=int, default=2)
    args = ap.parse_args()

    from transformers import (AutoProcessor, MoonshineForConditionalGeneration, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)

    rows = [json.loads(x) for x in open(DATA / "manifest.jsonl")]
    rows = [r for r in rows if r["text"].strip() and not (args.holdout and r.get("rec") == args.holdout)]
    rows += [r for r in rows if r["source"].startswith("household")] * (args.household_weight - 1)
    if args.boost:
        import re
        hit = [r for r in rows if re.search(args.boost, r["text"], re.I)]
        rows += hit * (args.boost_weight - 1)
        print(f"boost: {len(hit)} rows matching {args.boost!r} x{args.boost_weight}", flush=True)
    random.Random(7).shuffle(rows)
    print(f"{len(rows)} training clips")

    proc = AutoProcessor.from_pretrained(args.model)
    model = MoonshineForConditionalGeneration.from_pretrained(args.model)

    class Clips(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            a, _ = sf.read(DATA / r["audio"], dtype="float32")
            # the tokenizer adds no end token: without it the model never learns to stop and repeats words
            return {"audio": a[: 16000 * 15], "labels": proc.tokenizer(r["text"]).input_ids + [model.config.eos_token_id]}

    def collate(batch):
        n = max(len(b["audio"]) for b in batch)
        audio = np.zeros((len(batch), n), dtype=np.float32)
        mask = np.zeros((len(batch), n), dtype=np.int64)
        for i, b in enumerate(batch):
            audio[i, : len(b["audio"])] = b["audio"]
            mask[i, : len(b["audio"])] = 1
        m = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), m), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            labels[i, : len(b["labels"])] = torch.tensor(b["labels"])
        if (labels[:, 0] == model.config.decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {"input_values": torch.tensor(audio), "attention_mask": torch.tensor(mask), "labels": labels}

    class Trainer(Seq2SeqTrainer):
        # transformers 5.x Moonshine shifts labels into decoder inputs and then uses a causal-LM loss that shifts
        # them a second time, so the model learns to skip a token. Compute the plain seq2seq loss here instead.
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            start = torch.full_like(labels[:, :1], model.config.decoder_start_token_id)
            dec = torch.cat([start, labels[:, :-1]], dim=1).masked_fill(after_padding(labels), model.config.pad_token_id)
            out = model(**inputs, decoder_input_ids=dec)
            loss = torch.nn.functional.cross_entropy(out.logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
            return (loss, out) if return_outputs else loss

    def after_padding(labels):
        prev = torch.cat([torch.zeros_like(labels[:, :1]), labels[:, :-1]], dim=1)
        return prev == -100

    trainer = Trainer(
        model=model, train_dataset=Clips(), data_collator=collate,
        args=Seq2SeqTrainingArguments(output_dir=str(DATA / "runs" / args.out), per_device_train_batch_size=args.batch,
                                      num_train_epochs=args.epochs, learning_rate=args.lr, warmup_ratio=0.05,
                                      lr_scheduler_type="cosine", bf16=True, logging_steps=20, save_strategy="steps", save_steps=500,
                                      save_total_limit=1,
                                      report_to="none", remove_unused_columns=False, dataloader_num_workers=4))
    trainer.train(resume_from_checkpoint=bool(args.resume) or None)
    out = DATA / "models" / args.out
    model.save_pretrained(out)
    proc.save_pretrained(out)
    (out / "base.txt").write_text(args.model)
    print("saved", out)


if __name__ == "__main__":
    main()

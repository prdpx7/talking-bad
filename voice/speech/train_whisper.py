"""Fine-tunes Whisper to write romanized Hinglish, on data/speech/manifest.jsonl (see make_corpus.py).

LoRA on the attention and MLP layers of encoder and decoder, language token English (the output is
Latin script), loss on the transcript. Household clips are never in training when --holdout names
their recording, so the household score stays honest.

Run (teacher environment):
  cd voice/teacher && uv run ../speech/train_whisper.py --out turbo-hinglish [--model openai/whisper-large-v3-turbo]
Output: data/speech/models/<out>/ (LoRA adapter + processor). Score it with eval_voice.py --stt whisper-lora:<out>
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "speech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint of this --out run")
    ap.add_argument("--holdout", default="", help="household recording to keep out of training, e.g. rec1")
    ap.add_argument("--household-weight", type=int, default=3, help="repeat household clips this many times")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                              WhisperProcessor)

    rows = [json.loads(x) for x in open(DATA / "manifest.jsonl")]
    rows = [r for r in rows if r["text"].strip() and not (args.holdout and r.get("rec") == args.holdout)]
    rows += [r for r in rows if r["source"].startswith("household")] * (args.household_weight - 1)
    random.Random(7).shuffle(rows)
    print(f"{len(rows)} training clips:", {s: sum(r['source'] == s for r in rows) for s in {r['source'] for r in rows}})

    proc = WhisperProcessor.from_pretrained(args.model, language="english", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.generation_config.language, model.generation_config.task = "english", "transcribe"
    model.generation_config.forced_decoder_ids = None
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.print_trainable_parameters()

    class Clips(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            a, _ = sf.read(DATA / r["audio"], dtype="float32")
            feats = proc.feature_extractor(a, sampling_rate=16000, return_tensors="np").input_features[0]
            labels = proc.tokenizer(r["text"]).input_ids
            return {"input_features": feats, "labels": labels}

    def collate(batch):
        feats = torch.tensor(np.stack([b["input_features"] for b in batch]), dtype=torch.bfloat16)
        n = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            labels[i, : len(b["labels"])] = torch.tensor(b["labels"])
        if (labels[:, 0] == model.config.decoder_start_token_id).all():  # the model adds the start token itself
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}

    trainer = Seq2SeqTrainer(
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

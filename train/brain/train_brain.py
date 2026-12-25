"""Fine-tunes a small LLM as the TV brain on data/brain/train.jsonl (see distill_brain.py).

LoRA on all linear layers, loss on the assistant reply only, then merged and exported to GGUF
for llama-server. One run per model; several can run at once on one GPU.

Run with the Unsloth environment, for example:
  ~/.unsloth/studio/unsloth_studio/bin/python train_brain.py --model unsloth/Qwen3.5-0.8B --out qwen08
Output: data/brain/models/<out>/ (merged weights) and data/brain/models/<out>.gguf
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "brain"
LLAMA_CPP = Path.home() / ".unsloth" / "llama.cpp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id of the base model")
    ap.add_argument("--out", required=True, help="name for the output folder and GGUF")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--data", default="train.jsonl", help="file in data/brain")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint of this --out run")
    ap.add_argument("--full", action="store_true", help="train all weights instead of LoRA (for tiny models)")
    args = ap.parse_args()

    from unsloth import FastLanguageModel  # import first: it patches transformers
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length=2048, load_in_4bit=False,
                                                   dtype=None, full_finetuning=args.full)
    if not args.full:
        model = FastLanguageModel.get_peft_model(
            model, r=args.rank, lora_alpha=args.rank, lora_dropout=0.0,
            target_modules="all-linear",  # layer names differ between model families (Qwen, LFM, Gemma, MiniCPM)
            use_gradient_checkpointing="unsloth", random_state=7)

    rows = [json.loads(x) for x in open(DATA / args.data)]
    random.Random(7).shuffle(rows)

    kw = {"enable_thinking": False} if "qwen" in args.model.lower() else {}

    def render(r):
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]},
                {"role": "assistant", "content": r["assistant"]}]
        try:
            return {"text": tok.apply_chat_template(msgs, tokenize=False, **kw)}
        except Exception:  # noqa: BLE001  (templates without a system role)
            msgs = [{"role": "user", "content": r["system"] + "\n\n" + r["user"]}, msgs[2]]
            return {"text": tok.apply_chat_template(msgs, tokenize=False, **kw)}

    ds = Dataset.from_list([render(r) for r in rows])
    # Turn markers of this model's chat template, for loss on the reply only.
    MARKERS = [("<|im_start|>user\n", "<|im_start|>assistant\n"),            # Qwen, LFM, MiniCPM (ChatML)
               ("<start_of_turn>user\n", "<start_of_turn>model\n"),          # Gemma 3
               ("<|turn>user\n", "<|turn>model\n")]                          # Gemma 4
    sample = ds[0]["text"]
    found = [(i, r) for i, r in MARKERS if i in sample and r in sample]
    if not found:
        sys.exit(f"unknown chat template, cannot mask the prompt:\n{sample[-500:]}")
    instruction_part, response_part = found[0]
    print("markers:", repr(instruction_part), repr(response_part))
    print(sample[-400:])

    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=ds,
        args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=args.batch,
                       gradient_accumulation_steps=1, num_train_epochs=args.epochs, learning_rate=args.lr,
                       lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=20, bf16=True,
                       optim="adamw_8bit", weight_decay=0.0, seed=7, report_to="none",
                       output_dir=str(DATA / "runs" / args.out), save_strategy="steps", save_steps=200,
                       save_total_limit=1, max_length=2048,
                       dataset_num_proc=4))
    trainer = train_on_responses_only(trainer, instruction_part=instruction_part, response_part=response_part)
    labels = trainer.train_dataset[0]["labels"]
    kept = [t for t in labels if t != -100]
    print(f"trained tokens in row 0: {len(kept)} of {len(labels)}:", repr(tok.decode(kept)[:200]))
    trainer.train(resume_from_checkpoint=bool(args.resume) or None)

    out = DATA / "models" / args.out
    if args.full:
        model.save_pretrained(str(out))
        tok.save_pretrained(str(out))
    else:
        model.save_pretrained_merged(str(out), tok, save_method="merged_16bit")
    gguf = DATA / "models" / f"{args.out}.gguf"
    subprocess.run([sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(out), "--outfile", str(gguf),
                    "--outtype", "bf16"], check=True)
    print("wrote", gguf)


if __name__ == "__main__":
    main()

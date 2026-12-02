"""Fine-tune a small open model on your own email style: SFT warm start, then DPO on your edits.

This is the offline half of the learning loop. Online, the bandit picks strategies and every
"Save as example" click logs a preference pair (prompt, chosen = what you sent, rejected = our draft)
to data/state/preferences.jsonl. Once you have a few dozen pairs, run this on a GPU box (e.g. a
cloud VM with course credits) to train a LoRA adapter, then serve the result with Ollama.

    pip install -r training/requirements.txt
    python training/train.py sft --base Qwen/Qwen2.5-1.5B-Instruct --out runs/sft
    python training/train.py dpo --base Qwen/Qwen2.5-1.5B-Instruct --adapter runs/sft --out runs/dpo

The SFT stage teaches format and voice from data/examples.json + data/user_examples.jsonl.
The DPO stage (Direct Preference Optimization, a stable RL-from-preferences method that needs no
separate reward model or PPO loop) moves the model toward replies you keep and away from ones you edit.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sft_records() -> list[dict]:
    from app.profile import Profile
    from app.prompts import reply_system

    profile_path = ROOT / "config" / "profile.yaml"
    profile = Profile.load(profile_path if profile_path.exists() else ROOT / "config" / "profile.example.yaml")
    system = reply_system(profile, 160)
    rows = json.loads((ROOT / "data" / "examples.json").read_text())
    rows += _load_jsonl(ROOT / "data" / "user_examples.jsonl")
    out = []
    for r in rows:
        name = re.match(r"([A-Za-z]+)", r.get("sender", "")) or None
        user = (f"Detected intents: {', '.join(r.get('intents', []))}\n"
                f"Artifacts to include: {', '.join('{{' + a + '}}' for a in r.get('artifacts', [])) or 'none'}\n"
                f"Reply to this email.\n<sender_name>{name.group(1).title() if name else ''}</sender_name>\n"
                f"<email>\nSubject: {r['subject']}\n{r['body']}\n</email>")
        out.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                 {"role": "assistant", "content": r["reply"]}]})
    return out


def dpo_records(min_margin: float) -> list[dict]:
    pairs = _load_jsonl(ROOT / "data" / "state" / "preferences.jsonl")
    out = []
    for p in pairs:
        if p["chosen"].strip() == p["rejected"].strip() or p.get("reward", 0) > 1 - min_margin:
            continue  # nearly identical: too little signal
        prompt = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["prompt"]}]
        out.append({"prompt": prompt, "chosen": [{"role": "assistant", "content": p["chosen"]}],
                    "rejected": [{"role": "assistant", "content": p["rejected"]}]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sft", "dpo", "export-data"])
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter to start from (e.g. the SFT run)")
    ap.add_argument("--out", default="runs/out")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--beta", type=float, default=0.1, help="DPO temperature")
    ap.add_argument("--min-margin", type=float, default=0.05, help="skip pairs with reward above 1 - margin")
    args = ap.parse_args()

    if args.stage == "export-data":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, recs in (("sft.jsonl", sft_records()), ("dpo.jsonl", dpo_records(args.min_margin))):
            (out / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n")
            print(f"wrote {len(recs)} records to {out / name}")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        lora = None

    if args.stage == "sft":
        data = Dataset.from_list(sft_records())
        cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr or 2e-4,
                        per_device_train_batch_size=4, gradient_accumulation_steps=2, logging_steps=5,
                        save_strategy="epoch", bf16=dtype == torch.bfloat16, report_to=[])
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=data, processing_class=tok, peft_config=lora)
    else:
        recs = dpo_records(args.min_margin)
        if len(recs) < 8:
            sys.exit(f"Only {len(recs)} usable preference pairs; collect more feedback first (8+).")
        cfg = DPOConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr or 5e-6,
                        beta=args.beta, per_device_train_batch_size=2, gradient_accumulation_steps=4,
                        logging_steps=5, save_strategy="epoch", bf16=dtype == torch.bfloat16, report_to=[])
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(recs), processing_class=tok,
                             peft_config=lora)

    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved adapter to {args.out}. See training/README.md to merge it and serve it with Ollama.")


if __name__ == "__main__":
    main()

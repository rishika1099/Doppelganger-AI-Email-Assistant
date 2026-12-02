# Training your own reply model (SFT + DPO)

The backend learns online in two ways: the strategy bandit, and new examples you save. This folder is the
offline part: it fine-tunes a small open model so the *model itself* writes like you.

1. **Collect data.** Use the extension normally. Every time you edit a draft and click **Save as example**,
   the backend appends `{prompt, chosen: what you sent, rejected: our draft}` to `data/state/preferences.jsonl`.
2. **Check what you have**
   ```bash
   python training/train.py export-data --out runs/data
   ```
3. **Train on a GPU box** (a T4/L4/A100 cloud VM is plenty for a 1.5B to 3B model with LoRA)
   ```bash
   pip install -r training/requirements.txt
   python training/train.py sft --base Qwen/Qwen2.5-1.5B-Instruct --out runs/sft
   python training/train.py dpo --base Qwen/Qwen2.5-1.5B-Instruct --adapter runs/sft --out runs/dpo
   ```
4. **Serve it with Ollama.** Merge the adapter (`PeftModel.from_pretrained(...).merge_and_unload()`, then
   `save_pretrained`), convert it to GGUF with llama.cpp's `convert_hf_to_gguf.py`, and create a model with a
   `Modelfile` (`FROM ./model.gguf`). Then set `LLM_PROVIDER=ollama` and `LLM_MODEL=<your model name>`.
5. **Measure it.** `python -m eval.run_eval --provider ollama --model <name>` and compare with the base model.

Why DPO: it optimizes the same objective as RLHF (maximize the preference reward with a KL penalty to the
reference model) in closed form, so there is no reward model to train and no PPO instability. That makes
it a good fit for a few hundred personal preference pairs.

> These scripts are written against the current TRL / PEFT APIs but are not run in CI (they need a GPU).

"""Kaggle T4 (16 GB VRAM) QLoRA trainer for OpenCortex Meta-Skill LoRA (zero world trivia!).

Trains ONLY universal 'learn-to-tool' behaviors from benchmarks/meta_lora_dataset.jsonl
(ONE_TIME vs REUSABLE, ASK_USER honesty, POST JSON, pagination, 503 retry, deprecated v1->v2,
self-debugging, bare param extraction) onto Nanbeige4.3-3B WITHOUT baking in world facts.

NOTE: Designed for Kaggle T4 GPU (NOT executed on CPU-only dev VM).
Usage on Kaggle:
  pip install -q transformers peft bitsandbytes accelerate trl
  python3 kaggle/train_meta_lora_t4.py --base-model /kaggle/input/nanbeige-4-3-3b-hf
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def _nvidia_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        name, used, total, pwr = [x.strip() for x in out.split(",")[:4]]
        return {"gpu": name, "vram_used_mb": float(used), "vram_total_mb": float(total), "power_w": float(pwr)}
    except Exception as exc:
        return {"gpu": "unavailable", "error": str(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True, help="Path or HF ID for Nanbeige4.3-3B (safetensors)")
    ap.add_argument("--dataset", default="benchmarks/meta_lora_dataset.jsonl")
    ap.add_argument("--out-dir", default="outputs/meta_skill_lora")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dry-run", action="store_true", help="Validate dataset & config without GPU")
    args = ap.parse_args()

    ds_path = Path(args.dataset)
    rows = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 8, f"Dataset too small: {len(rows)}"
    print(f"Loaded {len(rows)} meta-skill traces from {ds_path}")
    print("GPU check:", _nvidia_telemetry())

    if args.dry_run:
        skills = {}
        for r in rows:
            skills[r["skill"]] = skills.get(r["skill"], 0) + 1
        print("DRY_RUN_OK | skills:", skills)
        return

    # Lazy GPU imports so --dry-run works on CPU-only boxes
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    def _fmt(row: dict) -> dict:
        return {"text": tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)}

    ds = Dataset.from_list([_fmt(r) for r in rows])
    t0 = time.perf_counter()
    pwr_start = _nvidia_telemetry()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=2,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        report_to="none",
    )
    trainer = SFTTrainer(model=model, train_dataset=ds, dataset_text_field="text", max_seq_length=1536, args=t_args)
    trainer.train()
    elapsed_s = time.perf_counter() - t0
    pwr_end = _nvidia_telemetry()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    meta = {
        "rows": len(rows),
        "epochs": args.epochs,
        "elapsed_s": round(elapsed_s, 2),
        "est_wh": round(((pwr_start.get("power_w", 0.0) + pwr_end.get("power_w", 0.0)) / 2.0) * (elapsed_s / 3600.0), 4),
        "pwr_start": pwr_start,
        "pwr_end": pwr_end,
        "next_step": "Convert adapter with llama.cpp convert_lora_to_gguf.py and pass --lora to llama-server to A/B vs frozen Nanbeige4.3-3B on benchmarks/heldout_mark4_messy.json!",
    }
    (out_dir / "train_telemetry.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("DONE:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

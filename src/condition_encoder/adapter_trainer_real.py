"""
Real LoRA fine-tuning module for Module B.

Default target: Qwen/Qwen3.5-4B (hybrid linear+full attention, multimodal config).
Also supports Qwen/Qwen3.5-9B via the 9B preset. Falls back gracefully to
legacy CausalLM-only models (e.g. Qwen2.5-*) when the multimodal architecture
is unavailable.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from .semi_supervised import build_adapter_design


def _slugify(value: str) -> str:
    cleaned = []
    for char in value.lower():
        if char.isalnum():
            cleaned.append(char)
        elif cleaned and cleaned[-1] != "-":
            cleaned.append("-")
    slug = "".join(cleaned).strip("-")
    return slug or "adapter"


def _build_run_dir(base_dir: Path, model_name: str, strategy: str) -> Path:
    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{stamp}_{_slugify(model_name)}_{_slugify(strategy)}"
    return base_dir / run_name


def _prepare_training_data(supervised_path: Path) -> list[dict]:
    """
    Load and prepare (text, condition) pairs for training.
    Converts condition dict to text format for instruction tuning.
    """
    data = []
    if not supervised_path.exists():
        return data
    
    with supervised_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    return data


def _condition_to_text(condition: dict) -> str:
    """Convert condition dict to readable text for training."""
    parts = []
    if "target_tissue" in condition:
        parts.append(f"Target tissue: {condition['target_tissue']}")
    if "transfection_efficiency_min" in condition:
        parts.append(f"Min transfection: {condition['transfection_efficiency_min']}")
    if "toxicity_max" in condition:
        parts.append(f"Max toxicity: {condition['toxicity_max']}")
    if "head_group" in condition:
        parts.append(f"Head group: {', '.join(condition['head_group'])}")
    if "linker" in condition:
        parts.append(f"Linker: {', '.join(condition['linker'])}")
    if "tail_length" in condition:
        parts.append(f"Tail length: {condition['tail_length']}")
    return "; ".join(parts)


def _build_instruction_dataset(data: list[dict]) -> list[dict]:
    """
    Convert (text, condition) pairs to instruction-following format.
    Format: {"instruction": ..., "input": ..., "output": ...}
    """
    dataset = []
    for item in data:
        text = item.get("text", "")
        condition = item.get("condition", {})
        condition_text = _condition_to_text(condition)
        
        dataset.append({
            "instruction": "Generate lipid design conditions based on the requirement.",
            "input": text,
            "output": condition_text,
        })
    return dataset


def _load_base_model(model_name: str, model_kwargs: dict[str, Any]):
    """Load base model with multimodal-first strategy.

    Qwen3.5 (`model_type=qwen3_5`) is a multimodal architecture
    (`Qwen3_5ForConditionalGeneration`). We try `AutoModelForImageTextToText`
    first, then fall back to `AutoModelForCausalLM` for legacy text-only
    bases (Qwen2.5-* etc.).

    Returns (model, lora_target_holder) where ``lora_target_holder`` is the
    submodule LoRA should be attached to (`model.language_model` for Qwen3.5,
    or ``model`` itself for plain CausalLM).
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    model_type = getattr(config, "model_type", "") or ""
    is_multimodal = model_type.startswith("qwen3_5") or hasattr(config, "vision_config")

    if is_multimodal:
        try:
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_name, **model_kwargs)
        except (ImportError, ValueError, KeyError) as exc:
            print(f"[adapter_trainer_real] AutoModelForImageTextToText load failed ({exc}); falling back to AutoModelForCausalLM.")
            model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            return model, model
        # Qwen3.5 multimodal model exposes the LM under `language_model`
        target = getattr(model, "language_model", None) or getattr(model, "text_model", None) or model
        return model, target

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    return model, model


def run_real_adapter_training(
    *,
    output_dir: Path,
    supervised_path: Path,
    unsupervised_path: Path,
    model_name: str = "Qwen/Qwen3.5-4B",
    training_strategy: str = "lora_contrastive",
    adapter_rank: int = 16,
    adapter_alpha: int = 32,
    adapter_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    warmup_steps: int = 100,
    max_steps: int = 800,
    checkpoint_interval: int = 5,
    batch_size: int = 4,
    grad_accum_steps: int | None = None,
    use_4bit: bool = False,
    gradient_checkpointing: bool = False,
    target_modules: Any = "all-linear",
    max_seq_length: int = 1024,
    device: str = "auto",
) -> dict[str, Any]:
    """
    Real LoRA fine-tuning using peft + transformers.
    
    Args:
        output_dir: Directory to save adapters
        supervised_path: Path to text_condition_pairs.jsonl
        unsupervised_path: Path to lipids_processed.csv (for future unsupervised pretraining)
        model_name: Base model name (HuggingFace format)
        training_strategy: "lora" or "lora_contrastive"
        use_4bit: Use 4-bit quantization (QLoRA) for memory efficiency
        device: "auto", "cuda", "cpu", or "mps"
    
    Returns:
        Training summary dict
    """
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoTokenizer,
            TrainingArguments,
            Trainer,
        )
        from datasets import Dataset
    except ImportError as e:
        raise ImportError(
            f"Missing required packages for real training: {e}\n"
            "Please install: pip install 'transformers>=4.57.0' peft datasets accelerate bitsandbytes"
        )

    # Determine device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"  # For Mac GPU
        else:
            device = "cpu"

    print(f"Using device: {device}")
    print(f"Loading model: {model_name}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model with quantization for memory efficiency
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if device != "cpu" else torch.float32,
    }

    if use_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = "auto"

    # 多模态优先加载（Qwen3.5），失败时退回 CausalLM。lora_target 是 LoRA 实际
    # 挂载的子模型（Qwen3.5 为 model.language_model）。
    model, lora_target = _load_base_model(model_name, model_kwargs)

    # Prepare for k-bit / gradient checkpointing
    if use_4bit and device == "cuda":
        lora_target = prepare_model_for_kbit_training(lora_target)
        if lora_target is not model:
            model.language_model = lora_target
    if gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        except Exception as exc:
            print(f"[adapter_trainer_real] gradient_checkpointing_enable failed: {exc}")

    # Configure LoRA. Qwen3.5 是 hybrid 注意力（linear+full），用 "all-linear"
    # 让 PEFT 自动覆盖所有 nn.Linear，避免漏掉线性注意力分支的投影。
    lora_config = LoraConfig(
        r=adapter_rank,
        lora_alpha=adapter_alpha,
        lora_dropout=adapter_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    wrapped = get_peft_model(lora_target, lora_config)
    if lora_target is model:
        model = wrapped
    else:
        # 多模态架构下把 PEFT 包装回去，确保 forward 路径一致
        model.language_model = wrapped
    if hasattr(wrapped, "print_trainable_parameters"):
        wrapped.print_trainable_parameters()
    
    # Prepare training data
    print("Preparing training data...")
    supervised_data = _prepare_training_data(supervised_path)
    if not supervised_data:
        raise ValueError(f"No supervised data found at {supervised_path}")
    
    dataset_dicts = _build_instruction_dataset(supervised_data)
    
    # Tokenize function. 通过 tokenizer.apply_chat_template 适配 Qwen3.5 的
    # special token id 体系（与 Qwen2.5 不同），同时也兼容 Qwen2.5-Instruct。
    def _format_one(instr: str, inp: str, out: str) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": instr}]
        if inp:
            messages.append({"role": "user", "content": inp})
        messages.append({"role": "assistant", "content": out})
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            # Fallback to legacy ChatML format if tokenizer lacks a chat template.
            user_block = f"<|im_start|>user\n{inp}<|im_end|>\n" if inp else ""
            return (
                f"<|im_start|>system\n{instr}<|im_end|>\n"
                f"{user_block}"
                f"<|im_start|>assistant\n{out}<|im_end|>"
            )

    def tokenize_function(examples):
        texts = [
            _format_one(instr, inp, out)
            for instr, inp, out in zip(examples["instruction"], examples["input"], examples["output"])
        ]
        tokenized = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_seq_length,
            return_tensors="pt",
        )
        tokenized["labels"] = tokenized["input_ids"].clone()
        return tokenized
    
    # Create dataset
    dataset = Dataset.from_list(dataset_dicts)
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    # Training arguments
    run_dir = _build_run_dir(output_dir, model_name, training_strategy)
    run_dir.mkdir(parents=True, exist_ok=True)
    
    effective_grad_accum = grad_accum_steps if grad_accum_steps else max(1, 16 // batch_size)
    training_args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=effective_grad_accum,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        learning_rate=learning_rate,
        fp16=False,
        bf16=device != "cpu",
        gradient_checkpointing=gradient_checkpointing,
        logging_steps=1,
        save_steps=checkpoint_interval,
        save_total_limit=3,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to="none",
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    print("Starting training...")
    train_result = trainer.train()
    
    # Save final adapter. 多模态架构下保存 PEFT 子模型即可（lm 主体）。
    save_target = model.language_model if hasattr(model, "language_model") and hasattr(model.language_model, "save_pretrained") and not hasattr(model, "save_pretrained") else model
    try:
        save_target.save_pretrained(run_dir / "final_adapter")
    except Exception:
        # PEFT wraps the language_model branch; fall back to that branch directly.
        if hasattr(model, "language_model"):
            model.language_model.save_pretrained(run_dir / "final_adapter")
        else:
            raise
    tokenizer.save_pretrained(run_dir / "final_adapter")

    # Save training summary
    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "run_dir": str(run_dir),
        "model_name": model_name,
        "training_strategy": training_strategy,
        "data": {
            "supervised_count": len(supervised_data),
            "train_samples": len(dataset_dicts),
        },
        "training": {
            "total_steps": train_result.global_step,
            "train_loss": train_result.training_loss,
            "train_runtime": train_result.metrics.get("train_runtime"),
            "effective_batch_size": batch_size * effective_grad_accum,
            "gradient_checkpointing": gradient_checkpointing,
            "use_4bit": use_4bit,
            "max_seq_length": max_seq_length,
        },
        "adapter": {
            "rank": adapter_rank,
            "alpha": adapter_alpha,
            "dropout": adapter_dropout,
            "target_modules": target_modules,
        },
        "status": "training_completed",
    }
    
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    
    print(f"Training completed. Adapter saved to: {run_dir / 'final_adapter'}")
    return summary


if __name__ == "__main__":
    # Smoke test with the smaller Qwen3.5 dense base.
    summary = run_real_adapter_training(
        output_dir=Path("data/generated/condition_encoder_adapter"),
        supervised_path=Path("data/labeled/text_condition_pairs.jsonl"),
        unsupervised_path=Path("data/processed/lipids_processed.csv"),
        model_name="Qwen/Qwen3.5-4B",
        training_strategy="lora",
        adapter_rank=8,
        max_steps=20,
        batch_size=1,
        grad_accum_steps=4,
        use_4bit=False,  # Disable for CPU/MPS testing
        gradient_checkpointing=False,
        target_modules="all-linear",
        max_seq_length=512,
        device="auto",
    )
    print(json.dumps(summary, indent=2))

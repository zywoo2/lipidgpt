"""Semi-supervised data loading and statistics for condition encoder (Module B)."""

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import random

import pandas as pd


# 预设：针对不同 Qwen3.5 规模的默认 LoRA / 训练超参
# - 4B：单卡 bf16 即可，可关闭 4bit 与 grad checkpointing
# - 9B：建议开启 QLoRA(4bit) + grad checkpointing 以适配 24G 单卡
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3_5_4b": {
        "model_name": "Qwen/Qwen3.5-4B",
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
        "learning_rate": 2e-4,
        "batch_size": 4,
        "grad_accum_steps": 4,
        "use_4bit": False,
        "gradient_checkpointing": False,
        "max_seq_length": 1024,
    },
    "qwen3_5_9b": {
        "model_name": "Qwen/Qwen3.5-9B",
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
        "learning_rate": 1.5e-4,
        "batch_size": 2,
        "grad_accum_steps": 8,
        "use_4bit": True,
        "gradient_checkpointing": True,
        "max_seq_length": 1024,
    },
}

def build_adapter_design(module_b_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal adapter design spec for LoRA-style fine-tuning.

    Reads `preset` (e.g. ``qwen3_5_4b`` / ``qwen3_5_9b``) from module_b_cfg
    and pulls defaults from ``MODEL_PRESETS``. Any field explicitly set in
    module_b_cfg overrides the preset.
    """
    preset_name = str(module_b_cfg.get("preset", "qwen3_5_4b"))
    preset = MODEL_PRESETS.get(preset_name, MODEL_PRESETS["qwen3_5_4b"])

    rank = int(module_b_cfg.get("adapter_rank", preset["rank"]))
    alpha = int(module_b_cfg.get("adapter_alpha", preset["alpha"]))
    dropout = float(module_b_cfg.get("adapter_dropout", preset["dropout"]))
    # Qwen3.5 是 hybrid 注意力（linear_attention + full_attention 混合），
    # 旧的 q/k/v/o_proj 列表只覆盖 1/4 的层，因此默认改为 "all-linear"
    # 让 PEFT 自动覆盖所有线性层；用户仍可通过 yaml 显式覆盖。
    target_modules = module_b_cfg.get("adapter_target_modules", "all-linear")
    learning_rate = float(module_b_cfg.get("adapter_lr", preset["learning_rate"]))
    warmup_steps = int(module_b_cfg.get("adapter_warmup_steps", 100))
    max_steps = int(module_b_cfg.get("adapter_max_steps", 800))
    checkpoint_interval = int(module_b_cfg.get("adapter_checkpoint_interval", 200))
    simulation_steps = int(module_b_cfg.get("adapter_simulation_steps", 20))
    batch_size = int(module_b_cfg.get("adapter_batch_size", preset["batch_size"]))
    grad_accum_steps = int(module_b_cfg.get("adapter_grad_accum_steps", preset["grad_accum_steps"]))
    use_4bit = bool(module_b_cfg.get("adapter_use_4bit", preset["use_4bit"]))
    gradient_checkpointing = bool(
        module_b_cfg.get("adapter_gradient_checkpointing", preset["gradient_checkpointing"])
    )
    max_seq_length = int(module_b_cfg.get("adapter_max_seq_length", preset["max_seq_length"]))

    return {
        "adapter_type": "lora",
        "enabled": True,
        "preset": preset_name,
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "target_modules": target_modules,
        "optimizer": "adamw",
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "max_steps": max_steps,
        "checkpoint_interval": checkpoint_interval,
        "simulation_steps": simulation_steps,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "use_4bit": use_4bit,
        "gradient_checkpointing": gradient_checkpointing,
        "max_seq_length": max_seq_length,
        "notes": "LoRA spec for Qwen3.5 hybrid-attention base; target_modules='all-linear' covers both full and linear attention layers.",
    }


def load_or_create_supervised_data(path: Path, initial_size: int = 50) -> tuple[list[dict], int]:
    """
    Load labeled (text, condition) pairs or create a template if not exists.
    
    Returns:
        (data_list, count) where data_list is list of dicts and count is length.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if path.exists():
        data = []
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        except Exception as e:
            print(f"Warning: failed to load supervised data from {path}: {e}")
            data = []
        return data, len(data)
    
    # Create template with example annotations
    template = [
        {
            "text": "Lipid targeting liver tissue with high transfection efficiency (>60%) and low toxicity (<10%)",
            "condition": {
                "target_tissue": "liver",
                "transfection_efficiency_min": 0.6,
                "toxicity_max": 0.1,
                "head_group": ["ionizable_amine"],
                "linker": ["ether"],
                "tail_length": "C18",
            },
            "source": "template",
            "annotator": "auto",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
        {
            "text": "Design ionizable lipid for intracellular delivery with reduced liver accumulation",
            "condition": {
                "target_tissue": "intracellular",
                "liver_accumulation_max": 0.2,
                "head_group": ["ionizable_amine"],
                "linker": ["ether", "amide"],
                "tail_length": "C16-C18",
            },
            "source": "template",
            "annotator": "auto",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
    ]
    
    # Write template
    with path.open("w", encoding="utf-8") as f:
        for item in template:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"Created template supervised data at {path} with {len(template)} examples")
    return template, len(template)


def compute_encoder_stats(
    supervised_count: int,
    unsupervised_count: int,
    model_name: str = "unknown",
    training_strategy: str = "unknown",
    adapter_design: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute statistics for condition encoder training."""
    total = supervised_count + unsupervised_count
    sup_ratio = supervised_count / total if total > 0 else 0.0
    
    return {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "module": "B_condition_encoder",
        "data_composition": {
            "supervised_samples": supervised_count,
            "unsupervised_samples": unsupervised_count,
            "total_samples": total,
            "supervised_ratio": round(sup_ratio, 4),
            "unsupervised_ratio": round(1.0 - sup_ratio, 4),
        },
        "model_config": {
            "base_model": model_name,
            "training_strategy": training_strategy,
            "lora_enabled": True,
            "contrastive_learning_enabled": True,
        },
        "adapter_design": adapter_design or {"enabled": False},
        "training_plan": {
            "phase_1": "Unsupervised pretraining on all SMILES (650+)",
            "phase_2": f"Supervised fine-tuning on {supervised_count} labeled (text, condition) pairs",
            "phase_3": "Active learning: query uncertain samples for next labeling round",
            "total_phases": 3,
        },
        "expected_performance": {
            "phase_1_target": "Learn molecule structure embeddings",
            "phase_2_target": "75%+ text-to-condition mapping accuracy",
            "phase_3_target": "Improve to 85%+ with iterative labeling",
        },
    }

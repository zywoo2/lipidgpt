from src.condition_encoder.semi_supervised import build_adapter_design, MODEL_PRESETS


def test_build_adapter_design_defaults_qwen3_5_4b() -> None:
    """Default preset should be Qwen3.5-4B with all-linear target modules."""
    design = build_adapter_design({})
    assert design["adapter_type"] == "lora"
    assert design["enabled"] is True
    assert design["preset"] == "qwen3_5_4b"
    assert design["rank"] == 16
    # Qwen3.5 hybrid attention -> use "all-linear" so PEFT covers every nn.Linear
    assert design["target_modules"] == "all-linear"
    # 4B preset defaults: bf16 single-card friendly (no 4bit / no grad checkpointing)
    assert design["use_4bit"] is False
    assert design["gradient_checkpointing"] is False
    assert design["batch_size"] == 4


def test_build_adapter_design_qwen3_5_9b_preset() -> None:
    """9B preset should turn on QLoRA + grad checkpointing automatically."""
    design = build_adapter_design({"preset": "qwen3_5_9b"})
    assert design["preset"] == "qwen3_5_9b"
    assert design["use_4bit"] is True
    assert design["gradient_checkpointing"] is True
    assert design["batch_size"] == 2
    assert design["grad_accum_steps"] == 8


def test_build_adapter_design_overrides_win_over_preset() -> None:
    """User-provided fields should override preset defaults."""
    design = build_adapter_design(
        {
            "preset": "qwen3_5_9b",
            "adapter_rank": 8,
            "adapter_alpha": 16,
            "adapter_dropout": 0.1,
            "adapter_lr": 1e-4,
            "adapter_target_modules": ["q_proj", "v_proj"],
            "adapter_use_4bit": False,
            "adapter_batch_size": 1,
            "adapter_max_seq_length": 2048,
        }
    )
    assert design["rank"] == 8
    assert design["alpha"] == 16
    assert design["dropout"] == 0.1
    assert design["learning_rate"] == 1e-4
    assert design["target_modules"] == ["q_proj", "v_proj"]
    assert design["use_4bit"] is False
    assert design["batch_size"] == 1
    assert design["max_seq_length"] == 2048


def test_model_presets_registry_contains_4b_and_9b() -> None:
    assert "qwen3_5_4b" in MODEL_PRESETS
    assert "qwen3_5_9b" in MODEL_PRESETS
    assert MODEL_PRESETS["qwen3_5_4b"]["model_name"] == "Qwen/Qwen3.5-4B"
    assert MODEL_PRESETS["qwen3_5_9b"]["model_name"] == "Qwen/Qwen3.5-9B"

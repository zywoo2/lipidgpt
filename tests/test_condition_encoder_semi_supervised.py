from pathlib import Path
import json

from src.condition_encoder.semi_supervised import (
    load_or_create_supervised_data,
    compute_encoder_stats,
)


def test_load_or_create_supervised_data_creates_template(tmp_path: Path) -> None:
    path = tmp_path / "labeled" / "text_condition_pairs.jsonl"
    data, count = load_or_create_supervised_data(path, initial_size=50)

    assert path.exists()
    assert count >= 2
    assert len(data) == count
    assert "text" in data[0]
    assert "condition" in data[0]


def test_compute_encoder_stats_has_ratios() -> None:
    stats = compute_encoder_stats(
        supervised_count=50,
        unsupervised_count=200,
        model_name="Qwen2.5-14B",
        training_strategy="lora_contrastive",
    )

    assert stats["module"] == "B_condition_encoder"
    assert stats["data_composition"]["total_samples"] == 250
    assert stats["data_composition"]["supervised_ratio"] == 0.2
    assert stats["model_config"]["lora_enabled"] is True

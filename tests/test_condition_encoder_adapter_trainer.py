from pathlib import Path

from src.condition_encoder.adapter_trainer import run_adapter_training


def test_run_adapter_training_writes_artifacts(tmp_path: Path) -> None:
    summary = run_adapter_training(
        output_dir=tmp_path / "adapters",
        supervised_count=30,
        unsupervised_count=49561,
        adapter_design={
            "adapter_type": "lora",
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "warmup_steps": 100,
            "max_steps": 800,
            "simulation_steps": 8,
            "checkpoint_interval": 4,
        },
        model_name="Qwen2.5-14B",
        training_strategy="lora_contrastive",
    )

    run_dir = Path(summary["run_dir"])
    assert (run_dir / "adapter_manifest.json").exists()
    assert (run_dir / "training_state.json").exists()
    assert (run_dir / "checkpoint-0001" / "adapter_config.json").exists()
    assert (run_dir / "checkpoint-0004" / "adapter_config.json").exists()
    assert (run_dir / "checkpoint-0008" / "adapter_config.json").exists()
    assert (run_dir / "metrics_trace.json").exists()
    assert (run_dir / "logs" / "train.log").exists()
    assert summary["status"] == "scaffold_simulation_completed"
    assert summary["checkpoint"]["rank"] == 16
    assert summary["metrics_summary"]["trace_points"] == 8

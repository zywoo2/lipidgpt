"""Adapter training module for Module B.

Supports both scaffold simulation mode and real LoRA fine-tuning mode.
Set `real_training=True` in run_adapter_training() to use real training.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any
import warnings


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


def _run_simulation(
    *,
    run_dir: Path,
    logs_dir: Path,
    supervised_count: int,
    unsupervised_count: int,
    adapter_design: dict[str, Any],
    model_name: str,
    training_strategy: str,
    simulation_steps: int,
) -> dict[str, Any]:
    """Run scaffold simulation (original behavior)."""
    warmup_steps = int(adapter_design.get("warmup_steps", 100))
    max_steps = int(adapter_design.get("max_steps", 800))
    checkpoint_interval = int(adapter_design.get("checkpoint_interval", 200))
    rank = int(adapter_design.get("rank", 16))
    effective_batch_size = max(1, min(16, supervised_count // 4 or 1))

    simulation_steps = max(1, min(simulation_steps, max_steps))
    checkpoint_interval = max(1, checkpoint_interval)

    train_trace: list[dict[str, Any]] = []
    checkpoint_paths: list[str] = []
    log_lines: list[str] = []

    for step in range(1, simulation_steps + 1):
        phase = "warmup" if step <= warmup_steps else "train"
        loss = 1.25 * math.exp(-step / max(8.0, simulation_steps / 2.0)) + 0.06
        lr_scale = min(1.0, step / max(1, warmup_steps))
        effective_lr = float(adapter_design.get("learning_rate", 2e-4)) * lr_scale
        train_trace.append({
            "step": step,
            "phase": phase,
            "loss": round(loss, 6),
            "learning_rate": round(effective_lr, 8),
        })
        log_lines.append(f"step={step:04d} phase={phase} loss={loss:.6f} lr={effective_lr:.8f}")

        if step == 1 or step % checkpoint_interval == 0 or step == simulation_steps:
            checkpoint_dir = run_dir / f"checkpoint-{step:04d}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_payload = {
                "base_model": model_name,
                "training_strategy": training_strategy,
                "adapter_design": adapter_design,
                "step": step,
                "loss": round(loss, 6),
                "phase": phase,
            }
            (checkpoint_dir / "adapter_config.json").write_text(
                json.dumps(checkpoint_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            checkpoint_paths.append(str(checkpoint_dir))

    first_loss = train_trace[0]["loss"] if train_trace else None
    final_loss = train_trace[-1]["loss"] if train_trace else None
    relative_improvement = 0.0
    if first_loss and final_loss is not None and first_loss > 0:
        relative_improvement = (first_loss - final_loss) / first_loss

    return {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "run_dir": str(run_dir),
        "checkpoint_paths": checkpoint_paths,
        "logs_dir": str(logs_dir),
        "status": "scaffold_simulation_completed",
        "model_name": model_name,
        "training_strategy": training_strategy,
        "adapter_design": adapter_design,
        "data": {
            "supervised_count": supervised_count,
            "unsupervised_count": unsupervised_count,
            "total_count": supervised_count + unsupervised_count,
        },
        "schedule": {
            "warmup_steps": warmup_steps,
            "max_steps": max_steps,
            "simulation_steps": simulation_steps,
            "checkpoint_interval": checkpoint_interval,
            "estimated_epochs": 3 if supervised_count >= 30 else 1,
            "effective_batch_size": effective_batch_size,
        },
        "checkpoint": {
            "format": "module_b_adapter_v1",
            "adapter_type": adapter_design.get("adapter_type", "lora"),
            "rank": rank,
        },
        "metrics_summary": {
            "initial_loss": first_loss,
            "final_loss": final_loss,
            "relative_improvement": round(relative_improvement, 4),
            "trace_points": len(train_trace),
        },
        "train_trace": train_trace,
        "log_lines": log_lines,
    }


def run_adapter_training(
    *,
    output_dir: Path,
    supervised_count: int,
    unsupervised_count: int,
    adapter_design: dict[str, Any],
    model_name: str,
    training_strategy: str,
    real_training: bool = False,
    supervised_path: Path | None = None,
    unsupervised_path: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """
    Run adapter training (simulation or real).
    
    Args:
        real_training: If True, use real LoRA training (requires peft/transformers).
                       If False, run scaffold simulation (default).
        supervised_path: Path to text_condition_pairs.jsonl (required for real training)
        unsupervised_path: Path to lipids_processed.csv (for future use)
        device: "auto", "cuda", "cpu", or "mps"
    """
    run_dir = _build_run_dir(output_dir, model_name, training_strategy)
    logs_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if real_training:
        try:
            from .adapter_trainer_real import run_real_adapter_training
            summary = run_real_adapter_training(
                output_dir=output_dir,
                supervised_path=supervised_path or Path("data/labeled/text_condition_pairs.jsonl"),
                unsupervised_path=unsupervised_path or Path("data/processed/lipids_processed.csv"),
                model_name=model_name,
                training_strategy=training_strategy,
                adapter_rank=adapter_design.get("rank", 16),
                adapter_alpha=adapter_design.get("alpha", 32),
                adapter_dropout=adapter_design.get("dropout", 0.05),
                learning_rate=adapter_design.get("learning_rate", 2e-4),
                warmup_steps=adapter_design.get("warmup_steps", 100),
                max_steps=adapter_design.get("max_steps", 800),
                checkpoint_interval=adapter_design.get("checkpoint_interval", 5),
                batch_size=int(adapter_design.get("batch_size", 4)),
                grad_accum_steps=adapter_design.get("grad_accum_steps"),
                # Honour preset-driven flags; fall back to legacy "auto-on-cuda"
                # only when the design did not explicitly set use_4bit.
                use_4bit=bool(
                    adapter_design.get("use_4bit", device == "cuda")
                ),
                gradient_checkpointing=bool(adapter_design.get("gradient_checkpointing", False)),
                target_modules=adapter_design.get("target_modules", "all-linear"),
                max_seq_length=int(adapter_design.get("max_seq_length", 1024)),
                device=device,
            )
            # Write unified artifacts so downstream readers share the same contract
            # as the simulation branch (adapter_manifest/training_state/metrics_trace/logs).
            real_run_dir = Path(summary.get("run_dir", run_dir))
            real_logs_dir = real_run_dir / "logs"
            real_run_dir.mkdir(parents=True, exist_ok=True)
            real_logs_dir.mkdir(parents=True, exist_ok=True)

            training_info = summary.get("training", {}) or {}
            final_step = training_info.get("total_steps")
            final_loss = training_info.get("train_loss")

            (real_run_dir / "adapter_manifest.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (real_run_dir / "training_state.json").write_text(
                json.dumps({
                    "step": final_step,
                    "loss": final_loss,
                    "phase": "train",
                    "status": summary.get("status", "training_completed"),
                    "updated_at": datetime.utcnow().isoformat() + "Z",
                }, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # Real trainer does not produce per-step trace in this summary; keep
            # an empty list to preserve the file contract.
            (real_run_dir / "metrics_trace.json").write_text(
                json.dumps(summary.get("train_trace", []), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (real_logs_dir / "train.log").write_text(
                "Adapter real training (LoRA) completed.\n"
                f"supervised={supervised_count}, unsupervised={unsupervised_count}, "
                f"rank={adapter_design.get('rank', 16)}, "
                f"final_step={final_step}, final_loss={final_loss}\n",
                encoding="utf-8",
            )
            # Expose unified keys used by the simulation branch consumers.
            summary.setdefault("logs_dir", str(real_logs_dir))
            summary.setdefault("checkpoint_paths", [str(real_run_dir / "final_adapter")])
            return summary
        except ImportError as e:
            warnings.warn(f"Real training unavailable ({e}), falling back to simulation.")
            real_training = False

    if not real_training:
        simulation_steps = int(adapter_design.get("simulation_steps", 20))
        summary = _run_simulation(
            run_dir=run_dir,
            logs_dir=logs_dir,
            supervised_count=supervised_count,
            unsupervised_count=unsupervised_count,
            adapter_design=adapter_design,
            model_name=model_name,
            training_strategy=training_strategy,
            simulation_steps=simulation_steps,
        )
        # Write output files
        (run_dir / "adapter_manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (run_dir / "training_state.json").write_text(
            json.dumps({
                "step": simulation_steps,
                "loss": summary["metrics_summary"]["final_loss"],
                "phase": "train",
                "status": "scaffold_simulation_completed",
                "updated_at": datetime.utcnow().isoformat() + "Z",
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (run_dir / "metrics_trace.json").write_text(
            json.dumps(summary.get("train_trace", []), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (logs_dir / "train.log").write_text(
            "Adapter training scaffold simulation completed.\n"
            f"supervised={supervised_count}, unsupervised={unsupervised_count}, "
            f"rank={adapter_design.get('rank', 16)}\n"
            + "\n".join(summary.get("log_lines", []))
            + "\n",
            encoding="utf-8",
        )

    return summary
#!/usr/bin/env python
"""
Test script for Module B (LoRA training) and Module C (diffusion training).

Usage:
    # Test simulation mode (no GPU required)
    python scripts/test_training.py --mode simulation
    
    # Test real training (requires GPU and dependencies)
    python scripts/test_training.py --mode real --module b
    python scripts/test_training.py --mode real --module c
"""

import argparse
import json
from pathlib import Path
import sys


def test_module_b_simulation():
    """Test Module B in simulation mode."""
    print("=" * 60)
    print("Testing Module B (Condition Encoder) - Simulation Mode")
    print("=" * 60)
    
    try:
        from src.condition_encoder.pipeline import run_condition_encoder
        
        # Load test config
        config = {
            "semi_supervised": {"enabled": True},
            "module_b_config": {
                "model_name": "Qwen2.5-14B",
                "training_strategy": "lora_contrastive",
                "adapter_rank": 16,
                "adapter_alpha": 32,
                "adapter_dropout": 0.05,
                "adapter_lr": 2e-4,
                "adapter_warmup_steps": 100,
                "adapter_max_steps": 800,
                "adapter_checkpoint_interval": 5,
                "adapter_simulation_steps": 20,
                "supervised_data_path": "data/labeled/text_condition_pairs.jsonl",
                "unsupervised_data_path": "data/processed/lipids_processed.csv",
            },
            "data": {
                "processed_dir": "data/processed",
                "generated_dir": "data/generated",
            },
        }
        
        run_condition_encoder(config)
        print("\n✅ Module B simulation test PASSED!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Module B simulation test FAILED: {e}\n")
        return False


def test_module_b_real():
    """Test Module B with real LoRA training."""
    print("=" * 60)
    print("Testing Module B (Condition Encoder) - Real Training Mode")
    print("=" * 60)
    
    try:
        import torch
        from peft import LoraConfig
        from transformers import AutoTokenizer
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"\n❌ Missing dependencies: {e}")
        print("Please run: bash scripts/install_training_deps.sh")
        return False
    
    try:
        from src.condition_encoder.adapter_trainer_real import run_real_adapter_training
        
        # Use small model for testing
        summary = run_real_adapter_training(
            output_dir=Path("data/generated/condition_encoder_adapter"),
            supervised_path=Path("data/labeled/text_condition_pairs.jsonl"),
            unsupervised_path=Path("data/processed/lipids_processed.csv"),
            model_name="Qwen/Qwen2.5-3B",  # Small model for testing
            training_strategy="lora",
            adapter_rank=8,
            max_steps=10,  # Just a few steps for testing
            batch_size=1,
            use_4bit=False,
            device="auto",
        )
        
        print(f"\n✅ Module B real training test PASSED!")
        print(f"Summary: {json.dumps(summary, indent=2)}\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Module B real training test FAILED: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_module_c_simulation():
    """Test Module C in simulation mode."""
    print("=" * 60)
    print("Testing Module C (Diffusion Generator) - Simulation Mode")
    print("=" * 60)
    
    try:
        from src.diffusion_generator.pipeline import run_diffusion_generator
        
        config = {
            "data": {
                "processed_dir": "data/processed",
                "generated_dir": "data/generated",
            },
            "module_c_config": {
                "mode": "digress_discrete_scaffold",
                "target_candidates": 5,  # Small number for testing
                "max_sequence_length": 50,
                "diffusion_steps": 10,
                "beta_start": 0.02,
                "beta_end": 0.25,
                "real_training": False,
            },
            "project": {"seed": 42},
        }
        
        run_diffusion_generator(config)
        print("\n✅ Module C simulation test PASSED!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Module C simulation test FAILED: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_module_c_real():
    """Test Module C with real diffusion training."""
    print("=" * 60)
    print("Testing Module C (Diffusion Generator) - Real Training Mode")
    print("=" * 60)
    
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"\n❌ PyTorch not installed: {e}")
        print("Please run: bash scripts/install_training_deps.sh")
        return False
    
    try:
        from src.diffusion_generator.digress_scaffold import run_digress_scaffold
        
        # Create dummy SMILES data
        test_smiles = [
            "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
            "CCN(CC)CCOC(=O)CCCCCCCC",  # Simple lipid
            "CCCCCCCCCCCCCCCC(=O)OCCN",  # Another lipid
        ]
        
        artifacts = run_digress_scaffold(
            smiles_pool=test_smiles,
            target_candidates=3,
            max_len=50,
            diffusion_steps=10,
            beta_start=0.02,
            beta_end=0.25,
            seed=42,
            real_training=True,
            num_epochs=2,  # Just a few epochs for testing
            batch_size=2,
            learning_rate=1e-3,
            device="auto",
            checkpoint_dir="data/generated/diffusion_checkpoints",
        )
        
        print(f"\n✅ Module C real training test PASSED!")
        print(f"Generated {len(artifacts.candidates)} candidates")
        print(f"Metrics: {json.dumps(artifacts.metrics, indent=2)}\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Module C real training test FAILED: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Test training modules")
    parser.add_argument(
        "--mode",
        choices=["simulation", "real"],
        default="simulation",
        help="Test mode: simulation (no GPU) or real (requires GPU)",
    )
    parser.add_argument(
        "--module",
        choices=["a", "b", "c", "all"],
        default="all",
        help="Which module to test",
    )
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("LipidGPT Training Test Suite")
    print("=" * 60 + "\n")
    
    results = {}
    
    if args.module in ["b", "all"]:
        if args.mode == "simulation":
            results["B_simulation"] = test_module_b_simulation()
        else:
            results["B_real"] = test_module_b_real()
    
    if args.module in ["c", "all"]:
        if args.mode == "simulation":
            results["C_simulation"] = test_module_c_simulation()
        else:
            results["C_real"] = test_module_c_real()
    
    # Print summary
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name}: {status}")
    
    print("")
    
    # Return exit code
    all_passed = all(results.values())
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()

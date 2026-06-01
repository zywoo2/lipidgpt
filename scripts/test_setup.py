#!/usr/bin/env python3
"""
Test script to verify LipidGPT setup and basic functionality
"""

import sys
from pathlib import Path

def test_imports():
    """Test basic imports"""
    print("Testing basic imports...")
    
    try:
        import numpy as np
        print("✓ numpy")
    except ImportError as e:
        print(f"✗ numpy: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ pandas")
    except ImportError as e:
        print(f"✗ pandas: {e}")
        return False
    
    try:
        import torch
        print(f"✓ torch {torch.__version__}")
    except ImportError as e:
        print(f"✗ torch: {e}")
        return False
    
    try:
        import transformers
        print(f"✓ transformers {transformers.__version__}")
    except ImportError as e:
        print(f"✗ transformers: {e}")
        return False
    
    try:
        import src.common.config
        print("✓ src.common.config")
    except ImportError as e:
        print(f"✗ src.common.config: {e}")
        return False
    
    return True

def test_config_loading():
    """Test configuration loading"""
    print("\nTesting configuration loading...")
    
    try:
        from src.common.config import load_config
        config_path = Path("configs/default.yaml")
        if config_path.exists():
            cfg = load_config(config_path)
            print("✓ Configuration loaded successfully")
            print(f"  Project: {cfg.get('project', {}).get('name', 'Unknown')}")
            return True
        else:
            print("✗ Config file not found")
            return False
    except Exception as e:
        print(f"✗ Configuration loading failed: {e}")
        return False

def test_data_structure():
    """Test data directory structure"""
    print("\nTesting data structure...")
    
    data_dirs = ["data/raw", "data/processed", "data/fragments", "data/generated"]
    
    for dir_path in data_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✓ {dir_path}")
        else:
            print(f"⚠ {dir_path} (will be created during pipeline execution)")
    
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("LipidGPT Setup Test")
    print("=" * 60)
    
    success = True
    
    # Test imports
    if not test_imports():
        success = False
    
    # Test config loading
    if not test_config_loading():
        success = False
    
    # Test data structure
    if not test_data_structure():
        success = False
    
    print("\n" + "=" * 60)
    if success:
        print("✅ All tests passed! LipidGPT is ready for use.")
        print("\nNext steps:")
        print("1. Run the pipeline: python -m src.main --config configs/default.yaml")
        print("2. Check scripts/install_training_deps.sh for GPU support")
        print("3. Review configs/default.yaml for customization")
    else:
        print("❌ Some tests failed. Please check the dependencies.")
        print("\nTo install dependencies:")
        print("1. Create conda environment: conda env create -f environment.yml")
        print("2. Activate environment: conda activate lipidgpt")
        print("3. Install package: pip install -e .")
    print("=" * 60)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
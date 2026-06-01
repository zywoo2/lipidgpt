#!/bin/bash
#
# Install dependencies for real training (Module B and C)
# Usage: bash scripts/install_training_deps.sh
#

set -e

echo "Installing training dependencies for LipidGPT..."

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate lipidgpt

# Install PyTorch (CPU version for testing, CUDA version for GPU)
# For CPU only:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# For CUDA 11.8:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install transformers and peft for Module B (LoRA training)
pip install transformers peft accelerate bitsandbytes

# Install datasets for data loading
pip install datasets

# Install RDKit for SMILES validation (optional but recommended)
pip install rdkit-pypi

# Install other utilities
pip install tqdm tensorboard

echo ""
echo "Dependencies installed successfully!"
echo ""
echo "Next steps:"
echo "1. For Module B (LoRA training), edit configs/default.yaml and set:"
echo "     semi_supervised.enabled: true"
echo ""
echo "2. For Module C (diffusion training), edit configs/default.yaml and set:"
echo "     module_c_config.real_training: true"
echo ""
echo "3. Run the pipeline:"
echo "     python -m src.main --config configs/default.yaml"

# LipidGPT

LipidGPT is an AI-driven design framework for ionizable lipids in mRNA delivery.

## Project Status
**Current Version:** v0.1.0  
**Last Updated:** 2026-05-20

✅ **Completed:**
- Complete project architecture and modular design
- Data pipeline implementation
- Conditional encoder framework
- Diffusion generator implementation
- Validation and ranking modules
- Configuration system and testing framework

🚀 **Next Steps:**
- Install machine learning dependencies
- Run full pipeline with public data
- Train and optimize models
- Generate and validate lipid candidates

For detailed progress plan, see [PROJECT_PROGRESS_PLAN.md](PROJECT_PROGRESS_PLAN.md)

## Quick Start

### 1. Environment Setup
```bash
conda env create -f environment.yml
conda activate lipidgpt
pip install -e .
```

### 2. Install GPU Support (Recommended)
```bash
bash scripts/install_training_deps.sh
```

### 3. Test Setup
```bash
python scripts/test_setup.py
```

### 4. Run Pipeline
```bash
# Sync public data first
python -m src.data_pipeline.sync_public_data --raw-dir data/raw

# Run full pipeline
python -m src.main --config configs/default.yaml
```

## Configuration

Edit `configs/default.yaml` to customize:
- Enable/disable modules in `pipeline` section
- Configure model parameters in `module_b_config` and `module_c_config`
- Adjust data sources and limits

## Project Structure
- `data/`: raw, processed, fragments, generated data
- `src/`: modular pipeline implementation
- `configs/`: runtime and experiment settings
- `scripts/`: utility scripts
- `tests/`: unit and integration tests
- `docs/`: design and usage documents

## Key Features

### Module A: Data Pipeline
- Public data synchronization (LIPID MAPS, ChEMBL)
- Data cleaning and standardization
- Fragment extraction and deduplication

### Module B: Conditional Encoder
- Semi-supervised learning with Qwen3.5 models
- LoRA fine-tuning for text-to-condition mapping
- Active learning for continuous improvement

### Module C: Diffusion Generator
- Discrete diffusion for SMILES generation
- Scaffold-based generation with DIGRESS algorithm
- Novelty scoring and candidate selection

### Module D-F: Validation & Ranking
- Agile property prediction
- Molecular dynamics validation
- Multi-criteria ranking and active learning

## Development

### Running Tests
```bash
pytest tests/
```

### Code Style
Follow existing code conventions and add tests for new features.

## License
This project is for research purposes.

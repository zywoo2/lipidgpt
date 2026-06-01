# LipidGPT Architecture

## Layers
- Input layer: natural language design requirements.
- Generation layer: condition encoder + fragment-based diffusion generator.
- Validation layer: predictive scoring + molecular dynamics simulation.
- Decision layer: weighted ranking and candidate recommendation.
- Learning layer: active learning feedback loop.

## Module Mapping
- src/data_pipeline: dataset ingestion, public-source bootstrap (LIPID MAPS + ChEMBL), cleaning, fragment decomposition.
- src/condition_encoder: text-to-structure condition encoding.
- src/diffusion_generator: fragment-aware molecular generation.
- src/validation: AGILE and MD-based validation.
- src/ranking: multi-objective ranking and Pareto filtering.
- src/active_learning: uncertainty-driven iteration with lab feedback.

## Runtime Entry
- Main entry: python -m src.main --config configs/default.yaml

## Module A Notes
- If raw data is empty, Module A first attempts to bootstrap public data from LIPID MAPS and ChEMBL.
- If network bootstrap fails, Module A falls back to generating a local sample dataset so the pipeline remains runnable.

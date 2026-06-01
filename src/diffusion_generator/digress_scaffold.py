"""DiGress-inspired discrete diffusion for molecular SMILES generation.

Supports both scaffold simulation mode and real diffusion training mode.
Set `real_training=True` in run_digress_scaffold() to use real training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.diffusion_generator.conditioning import (
    GenerationCondition,
    annotate_candidate_quality,
    normalize_fragment_records,
    score_record_against_condition,
)


# NOTE: Real diffusion dependencies (torch, diffusion_model) are imported lazily
# inside real-training functions to keep scaffold mode lightweight.


PAD_TOKEN = "<PAD>"
MASK_TOKEN = "<MASK>"


@dataclass
class DiscreteDiffusionArtifacts:
    candidates: list[dict[str, Any]]
    metrics: dict[str, Any]
    model: Any | None = None
    vocab: list[str] | None = None
    token_to_idx: dict[str, int] | None = None


def _build_vocab(smiles_list: list[str]) -> list[str]:
    charset: set[str] = set()
    for s in smiles_list:
        charset.update(s)
    vocab = [PAD_TOKEN, MASK_TOKEN] + sorted(charset)
    return vocab


def _tokenize(smiles: str, max_len: int, token_to_idx: dict[str, int]) -> list[int]:
    tokens = [token_to_idx.get(c, 0) for c in smiles[:max_len]]
    if len(tokens) < max_len:
        tokens.extend([0] * (max_len - len(tokens)))
    return tokens


def _detokenize(tokens: list[int], vocab: list[str]) -> str:
    out = []
    for idx in tokens:
        if idx == 0:  # PAD
            break
        if idx == 1:  # MASK
            continue
        if idx < len(vocab):
            out.append(vocab[idx])
    return "".join(out)


def _make_beta_schedule(steps: int, beta_start: float, beta_end: float) -> list[float]:
    if steps <= 1:
        return [beta_end]
    gap = (beta_end - beta_start) / (steps - 1)
    return [beta_start + i * gap for i in range(steps)]


def _build_position_token_bank(
    tokenized_smiles: list[list[str]], max_len: int
) -> list[list[str]]:
    bank: list[list[str]] = [[] for _ in range(max_len)]
    for seq in tokenized_smiles:
        for i, token in enumerate(seq):
            if token not in {PAD_TOKEN, MASK_TOKEN}:
                bank[i].append(token)
    return bank


def _forward_noising(
    tokens: list[str], betas: list[float], rng: random.Random
) -> list[str]:
    seq = list(tokens)
    for beta in betas:
        for i, token in enumerate(seq):
            if token == PAD_TOKEN:
                continue
            if rng.random() < beta:
                seq[i] = MASK_TOKEN
    return seq


def _reverse_denoising(
    noisy_tokens: list[str],
    betas: list[float],
    position_bank: list[list[str]],
    vocab: list[str],
    rng: random.Random,
) -> list[str]:
    seq = list(noisy_tokens)
    valid_tokens = [v for v in vocab if v not in {PAD_TOKEN, MASK_TOKEN}]

    for beta in reversed(betas):
        denoise_prob = min(0.95, 0.25 + beta)
        for i, token in enumerate(seq):
            if token != MASK_TOKEN:
                continue
            if rng.random() > denoise_prob:
                continue
            candidates = position_bank[i] if i < len(position_bank) and position_bank[i] else valid_tokens
            seq[i] = rng.choice(candidates) if candidates else "C"

    # Final fill for unresolved mask tokens
    for i, token in enumerate(seq):
        if token == MASK_TOKEN:
            candidates = position_bank[i] if i < len(position_bank) and position_bank[i] else valid_tokens
            seq[i] = rng.choice(candidates) if candidates else "C"

    return seq


def _run_simulation(
    *,
    smiles_pool: list[str],
    target_candidates: int,
    max_len: int,
    diffusion_steps: int,
    beta_start: float,
    beta_end: float,
    seed: int,
) -> DiscreteDiffusionArtifacts:
    """Run scaffold simulation (original behavior)."""
    rng = random.Random(seed)
    vocab = _build_vocab(smiles_pool)
    betas = _make_beta_schedule(diffusion_steps, beta_start, beta_end)

    tokenized = []
    for smiles in smiles_pool:
        seq = list(smiles[:max_len])
        if len(seq) < max_len:
            seq.extend([PAD_TOKEN] * (max_len - len(seq)))
        tokenized.append(seq)

    position_bank = _build_position_token_bank(tokenized, max_len)
    known = set(smiles_pool)

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    mask_ratios: list[float] = []

    attempts = 0
    max_attempts = max(target_candidates * 30, 500)

    while len(results) < target_candidates and attempts < max_attempts:
        attempts += 1
        base = rng.choice(tokenized)
        noisy = _forward_noising(base, betas, rng)
        mask_ratio = sum(1 for t in noisy if t == MASK_TOKEN) / max(1, sum(1 for t in noisy if t != PAD_TOKEN))
        mask_ratios.append(mask_ratio)
        denoised = _reverse_denoising(noisy, betas, position_bank, vocab, rng)
        smiles = "".join([t for t in denoised if t not in {PAD_TOKEN, MASK_TOKEN}])

        if not smiles or smiles in seen:
            continue
        seen.add(smiles)

        novelty = 0.0 if smiles in known else 1.0
        results.append(
            {
                "candidate_id": f"CAND-{len(results)+1:05d}",
                "smiles": smiles,
                "novelty_score": novelty,
                "generation_source": "digress_discrete_scaffold",
                "diffusion_steps": diffusion_steps,
                "max_len": max_len,
            }
        )

    metrics = {
        "generated": len(results),
        "attempts": attempts,
        "mean_mask_ratio": round(sum(mask_ratios) / len(mask_ratios), 4) if mask_ratios else 0.0,
        "unique_rate": round(len(results) / max(1, attempts), 4),
        "beta_start": beta_start,
        "beta_end": beta_end,
        "diffusion_steps": diffusion_steps,
        "vocab_size": len(vocab),
    }
    return DiscreteDiffusionArtifacts(candidates=results, metrics=metrics)


def _weighted_choice(
    records: list[dict[str, str]],
    weights: list[float],
    rng: random.Random,
) -> dict[str, str]:
    if not records:
        return {}
    total = sum(weights)
    if total <= 0:
        return rng.choice(records)

    threshold = rng.random() * total
    cursor = 0.0
    for record, weight in zip(records, weights):
        cursor += weight
        if cursor >= threshold:
            return record
    return records[-1]


def _candidate_from_fragments(
    *,
    anchor: dict[str, str],
    donor: dict[str, str],
    rng: random.Random,
    preferred_motifs: list[str],
    max_len: int,
) -> str:
    head = anchor.get("head_fragment") or anchor.get("smiles", "")[: max(1, max_len // 3)]
    linker = anchor.get("linker_fragment") or donor.get("linker_fragment") or ""
    tail = donor.get("tail_fragment") or donor.get("smiles", "")[-max(1, max_len // 2) :]

    if preferred_motifs and rng.random() < 0.35:
        motif = rng.choice(preferred_motifs)
        if motif not in head + linker + tail:
            linker = motif if not linker else linker

    candidate = f"{head}{linker}{tail}"
    if not candidate.strip():
        candidate = anchor.get("smiles", "")
    return candidate[:max_len].strip()


def _run_conditioned_simulation(
    *,
    smiles_pool: list[str],
    fragment_records: list[dict[str, Any]] | None,
    condition_profile: GenerationCondition | None,
    target_candidates: int,
    max_len: int,
    diffusion_steps: int,
    beta_start: float,
    beta_end: float,
    seed: int,
    cfg_scale: float,
    quality_threshold: float,
    max_attempts: int | None,
) -> DiscreteDiffusionArtifacts:
    """Condition-aware scaffold generator used before full model training.

    This is not a learned DiGress model; it is a deterministic landing path that
    exercises the Module B -> Module C condition contract and produces scored
    candidates for downstream validation.
    """

    rng = random.Random(seed)
    records = normalize_fragment_records(fragment_records, smiles_pool)
    known = {record["smiles"] for record in records if record.get("smiles")}
    condition_scores = [
        score_record_against_condition(record, condition_profile)
        for record in records
    ]
    weights = [1.0 + max(0.0, cfg_scale) * score for score in condition_scores]
    attempts_limit = max_attempts or max(target_candidates * 50, 500)

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    rejected_low_quality = 0
    raw_condition_scores: list[float] = []
    raw_quality_scores: list[float] = []
    raw_candidate_scores: list[float] = []

    attempts = 0
    while len(results) < target_candidates and attempts < attempts_limit:
        attempts += 1
        anchor = _weighted_choice(records, weights, rng)
        donor = _weighted_choice(records, weights, rng)
        if not anchor:
            break

        if rng.random() < 0.25:
            candidate = anchor.get("smiles", "")[:max_len].strip()
            source = "conditioned_anchor"
        else:
            candidate = _candidate_from_fragments(
                anchor=anchor,
                donor=donor,
                rng=rng,
                preferred_motifs=condition_profile.preferred_motifs if condition_profile else [],
                max_len=max_len,
            )
            source = "conditioned_fragment_recombine"

        if not candidate or candidate in seen:
            continue
        scores = annotate_candidate_quality(candidate, condition_profile)
        if scores["quality_score"] < quality_threshold:
            rejected_low_quality += 1
            continue

        seen.add(candidate)
        raw_condition_scores.append(scores["condition_score"])
        raw_quality_scores.append(scores["quality_score"])
        raw_candidate_scores.append(scores["candidate_score"])
        novelty = 0.0 if candidate in known else 1.0
        results.append(
            {
                "candidate_id": f"CAND-{len(results)+1:05d}",
                "smiles": candidate,
                "novelty_score": novelty,
                "condition_score": scores["condition_score"],
                "quality_score": scores["quality_score"],
                "candidate_score": scores["candidate_score"],
                "generation_source": source,
                "diffusion_steps": diffusion_steps,
                "max_len": max_len,
            }
        )

    metrics = {
        "generated": len(results),
        "attempts": attempts,
        "unique_rate": round(len(results) / max(1, attempts), 4),
        "beta_start": beta_start,
        "beta_end": beta_end,
        "diffusion_steps": diffusion_steps,
        "conditioned": True,
        "cfg_scale": cfg_scale,
        "quality_threshold": quality_threshold,
        "rejected_low_quality": rejected_low_quality,
        "mean_condition_score": round(sum(raw_condition_scores) / len(raw_condition_scores), 4)
        if raw_condition_scores else 0.0,
        "mean_quality_score": round(sum(raw_quality_scores) / len(raw_quality_scores), 4)
        if raw_quality_scores else 0.0,
        "mean_candidate_score": round(sum(raw_candidate_scores) / len(raw_candidate_scores), 4)
        if raw_candidate_scores else 0.0,
        "condition": condition_profile.as_report() if condition_profile else {"strategy": "none"},
    }
    return DiscreteDiffusionArtifacts(candidates=results, metrics=metrics)


def _run_real_diffusion(
    *,
    smiles_pool: list[str],
    target_candidates: int,
    max_len: int,
    diffusion_steps: int,
    num_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
    checkpoint_dir: Path | None = None,
) -> DiscreteDiffusionArtifacts:
    """Run real diffusion training and generation."""
    from .diffusion_model import train_diffusion_model

    print("Starting real diffusion training...")
    
    # Train model
    diffusion, vocab, token_to_idx = train_diffusion_model(
        smiles_list=smiles_pool,
        num_timesteps=diffusion_steps,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        checkpoint_dir=str(checkpoint_dir) if checkpoint_dir else None,
    )
    
    # Generate candidates
    print(f"Generating {target_candidates} candidates...")
    generated_tokens = diffusion.generate(
        num_candidates=target_candidates * 2,  # Generate more to filter duplicates
        max_length=max_len,
        temperature=1.0,
    )
    
    # Convert tokens to SMILES
    results = []
    seen = set()
    known = set(smiles_pool)
    
    for i in range(generated_tokens.shape[0]):
        tokens = generated_tokens[i].cpu().tolist()
        smiles = _detokenize(tokens, vocab)
        
        if not smiles or smiles in seen:
            continue
        seen.add(smiles)
        
        novelty = 0.0 if smiles in known else 1.0
        results.append(
            {
                "candidate_id": f"CAND-{len(results)+1:05d}",
                "smiles": smiles,
                "novelty_score": novelty,
                "generation_source": "digress_real_diffusion",
                "diffusion_steps": diffusion_steps,
                "max_len": max_len,
            }
        )
        
        if len(results) >= target_candidates:
            break
    
    metrics = {
        "generated": len(results),
        "vocab_size": len(vocab),
        "diffusion_steps": diffusion_steps,
        "num_epochs": num_epochs,
        "device": device,
    }
    
    return DiscreteDiffusionArtifacts(
        candidates=results,
        metrics=metrics,
        model=diffusion,
        vocab=vocab,
        token_to_idx=token_to_idx,
    )


def run_digress_scaffold(
    *,
    smiles_pool: list[str],
    target_candidates: int,
    max_len: int,
    diffusion_steps: int,
    beta_start: float,
    beta_end: float,
    seed: int,
    real_training: bool = False,
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device: str = "auto",
    checkpoint_dir: str | Path | None = None,
    fragment_records: list[dict[str, Any]] | None = None,
    condition_profile: GenerationCondition | None = None,
    cfg_scale: float = 0.0,
    quality_threshold: float = 0.0,
    max_attempts: int | None = None,
) -> DiscreteDiffusionArtifacts:
    """
    Run DiGress scaffold or real diffusion training.
    
    Args:
        real_training: If True, use real diffusion training (requires torch).
                       If False, run scaffold simulation (default).
        num_epochs: Number of training epochs (real training only)
        batch_size: Batch size (real training only)
        learning_rate: Learning rate (real training only)
        device: Device for training ("auto", "cuda", "cpu", "mps")
        checkpoint_dir: Directory to save checkpoints (real training only)
    """
    conditioned = bool(condition_profile and condition_profile.strategy != "none")

    if real_training:
        try:
            import torch  # noqa: F401
        except ImportError:
            print("Warning: PyTorch not installed. Falling back to simulation.")
            real_training = False
    
    if real_training:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if isinstance(checkpoint_dir, str):
            checkpoint_dir = Path(checkpoint_dir)
        
        return _run_real_diffusion(
            smiles_pool=smiles_pool,
            target_candidates=target_candidates,
            max_len=max_len,
            diffusion_steps=diffusion_steps,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )
    else:
        if conditioned:
            return _run_conditioned_simulation(
                smiles_pool=smiles_pool,
                fragment_records=fragment_records,
                condition_profile=condition_profile,
                target_candidates=target_candidates,
                max_len=max_len,
                diffusion_steps=diffusion_steps,
                beta_start=beta_start,
                beta_end=beta_end,
                seed=seed,
                cfg_scale=cfg_scale,
                quality_threshold=quality_threshold,
                max_attempts=max_attempts,
            )
        return _run_simulation(
            smiles_pool=smiles_pool,
            target_candidates=target_candidates,
            max_len=max_len,
            diffusion_steps=diffusion_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            seed=seed,
        )


if __name__ == "__main__":
    # Test simulation mode
    test_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CCN(CC)CCOC(=O)CCCCCCCC",
        "CCCCCCCCCCCCCCCC(=O)OCCN",
    ]
    
    print("Testing simulation mode...")
    artifacts = run_digress_scaffold(
        smiles_pool=test_smiles,
        target_candidates=5,
        max_len=50,
        diffusion_steps=10,
        beta_start=0.02,
        beta_end=0.25,
        seed=42,
        real_training=False,
    )
    print(f"Generated {len(artifacts.candidates)} candidates (simulation)")
    for c in artifacts.candidates:
        print(f"  {c['candidate_id']}: {c['smiles']} (novelty={c['novelty_score']})")

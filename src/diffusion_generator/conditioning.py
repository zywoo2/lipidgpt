"""Condition utilities for Module C generation.

The first landing step keeps condition handling lightweight and independent of
torch so the scaffold generator can run on CPU-only development machines. The
same profile object can later be fed into a learned condition encoder.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import re


LINKER_MOTIFS: dict[str, list[str]] = {
    "ester": ["C(=O)O", "OC(=O)", "COO", "CO"],
    "ether": ["COC", "O"],
    "amide": ["C(=O)N", "NC(=O)", "CON"],
    "amine": ["N", "CN"],
    "disulfide": ["SS"],
    "carbamate": ["OC(=O)N", "NC(=O)O"],
    "ketal": ["COC", "OCO"],
    "thioether": ["CSC", "S"],
}

HEAD_GROUP_MOTIFS: dict[str, list[str]] = {
    "ionizable_amine": ["N", "CN", "CCN"],
    "acetamide": ["NC(=O)C", "C(=O)N"],
    "guanidinium": ["NC(=N)N", "N=C(N)N"],
    "piperazine": ["N1CCNCC1", "NCCN"],
    "imidazole": ["n1", "N1C=NC"],
    "zwitterionic": ["[N+]", "[O-]"],
    "quaternary_ammonium": ["[N+]", "N+(C)"],
    "dendrimer": ["NCCN", "NC"],
}


@dataclass
class GenerationCondition:
    """Structured condition profile consumed by the generator."""

    source: str = "none"
    strategy: str = "none"
    sample_count: int = 0
    raw_condition: dict[str, Any] = field(default_factory=dict)
    target_tissue: list[str] = field(default_factory=list)
    head_group: list[str] = field(default_factory=list)
    linker: list[str] = field(default_factory=list)
    tail_length: str | None = None
    pka_range: list[float] | None = None
    toxicity_max: float | None = None
    transfection_efficiency_min: float | None = None
    transfection_efficiency_target: float | None = None
    preferred_motifs: list[str] = field(default_factory=list)
    avoid_motifs: list[str] = field(default_factory=list)

    def as_report(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "strategy": self.strategy,
            "sample_count": self.sample_count,
            "target_tissue": self.target_tissue,
            "head_group": self.head_group,
            "linker": self.linker,
            "tail_length": self.tail_length,
            "pka_range": self.pka_range,
            "toxicity_max": self.toxicity_max,
            "transfection_efficiency_min": self.transfection_efficiency_min,
            "transfection_efficiency_target": self.transfection_efficiency_target,
            "preferred_motifs": self.preferred_motifs,
            "avoid_motifs": self.avoid_motifs,
        }


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    return [str(value)] if str(value) else []


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_jsonl_conditions(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            condition = payload.get("condition")
            if isinstance(condition, dict):
                rows.append(condition)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _most_common_values(rows: list[dict[str, Any]], key: str, top_k: int = 3) -> list[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        counter.update(_as_list(row.get(key)))
    return [value for value, _ in counter.most_common(top_k)]


def _first_present_float(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [_as_float(row.get(key)) for row in rows]
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _first_present_pka_range(rows: list[dict[str, Any]]) -> list[float] | None:
    for row in rows:
        value = row.get("pka_range")
        if isinstance(value, list) and len(value) >= 2:
            low = _as_float(value[0])
            high = _as_float(value[1])
            if low is not None and high is not None:
                return [low, high]
    return None


def _select_tail_length(rows: list[dict[str, Any]]) -> str | None:
    counter: Counter[str] = Counter()
    for row in rows:
        tail = row.get("tail_length")
        if tail is None:
            tail = row.get("tail_lengths")
        if isinstance(tail, list):
            counter.update(str(v) for v in tail if str(v))
        elif tail:
            counter[str(tail)] += 1
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def _motifs_for_condition(profile: GenerationCondition) -> tuple[list[str], list[str]]:
    preferred: list[str] = []
    avoid: list[str] = []

    for item in profile.head_group:
        preferred.extend(HEAD_GROUP_MOTIFS.get(item, []))
    for item in profile.linker:
        preferred.extend(LINKER_MOTIFS.get(item, []))

    condition = profile.raw_condition
    for item in _as_list(condition.get("avoid_head_group")):
        avoid.extend(HEAD_GROUP_MOTIFS.get(item, []))
    for item in _as_list(condition.get("avoid_linker")):
        avoid.extend(LINKER_MOTIFS.get(item, []))

    # Stable order, no duplicates.
    preferred = list(dict.fromkeys(m for m in preferred if m))
    avoid = list(dict.fromkeys(m for m in avoid if m))
    return preferred, avoid


def build_generation_condition(
    *,
    explicit_condition: dict[str, Any] | None = None,
    supervised_path: Path | None = None,
    strategy: str = "aggregate",
    max_samples: int | None = 120,
) -> GenerationCondition:
    """Build a condition profile from config or labeled JSONL rows.

    Strategies:
    - ``explicit``: use ``explicit_condition`` exactly.
    - ``first``: use the first labeled condition row.
    - ``aggregate``: use common categorical values and averaged numeric targets.
    """

    if explicit_condition:
        rows = [explicit_condition]
        strategy = "explicit"
        source = "config"
    elif supervised_path:
        rows = _load_jsonl_conditions(supervised_path, limit=max_samples)
        source = str(supervised_path)
    else:
        rows = []
        source = "none"

    if not rows:
        return GenerationCondition(source=source, strategy="none", sample_count=0)

    if strategy == "first":
        condition = rows[0]
        selected_rows = [condition]
    else:
        condition = {
            "target_tissue": _most_common_values(rows, "target_tissue"),
            "head_group": _most_common_values(rows, "head_group"),
            "linker": _most_common_values(rows, "linker"),
            "tail_length": _select_tail_length(rows),
            "toxicity_max": _first_present_float(rows, "toxicity_max"),
            "transfection_efficiency_min": _first_present_float(
                rows, "transfection_efficiency_min"
            ),
            "transfection_efficiency_target": _first_present_float(
                rows, "transfection_efficiency_target"
            ),
            "pka_range": _first_present_pka_range(rows),
        }
        selected_rows = rows

    profile = GenerationCondition(
        source=source,
        strategy=strategy,
        sample_count=len(selected_rows),
        raw_condition=condition,
        target_tissue=_as_list(condition.get("target_tissue")),
        head_group=_as_list(condition.get("head_group")),
        linker=_as_list(condition.get("linker")),
        tail_length=str(condition.get("tail_length")) if condition.get("tail_length") else None,
        pka_range=condition.get("pka_range") if isinstance(condition.get("pka_range"), list) else None,
        toxicity_max=_as_float(condition.get("toxicity_max")),
        transfection_efficiency_min=_as_float(condition.get("transfection_efficiency_min")),
        transfection_efficiency_target=_as_float(condition.get("transfection_efficiency_target")),
    )
    preferred, avoid = _motifs_for_condition(profile)
    profile.preferred_motifs = preferred
    profile.avoid_motifs = avoid
    return profile


def normalize_fragment_records(rows: list[dict[str, Any]] | None, smiles_pool: list[str]) -> list[dict[str, str]]:
    """Normalize processed rows into generator-friendly fragment records."""

    records: list[dict[str, str]] = []
    if rows:
        for row in rows:
            smiles = str(row.get("smiles", "")).strip()
            if not smiles:
                continue
            records.append(
                {
                    "smiles": smiles,
                    "head_fragment": str(row.get("head_fragment", "") or "").strip(),
                    "linker_fragment": str(row.get("linker_fragment", "") or "").strip(),
                    "tail_fragment": str(row.get("tail_fragment", "") or "").strip(),
                }
            )
    if records:
        return records

    return [
        {
            "smiles": smiles,
            "head_fragment": "",
            "linker_fragment": "",
            "tail_fragment": "",
        }
        for smiles in smiles_pool
    ]


def _tail_length_score(text: str, tail_length: str | None) -> float:
    if not tail_length:
        return 0.0
    numbers = [int(n) for n in re.findall(r"C(\d+)", tail_length)]
    if not numbers:
        return 0.0
    carbon_count = text.count("C")
    target = sum(numbers) / len(numbers)
    # Broad lipid-tail tolerance: a 12-carbon miss still gets partial credit.
    return max(0.0, 1.0 - abs(carbon_count - target) / 12.0)


def score_text_against_condition(text: str, profile: GenerationCondition | None) -> float:
    """Heuristic condition adherence score in [0, 1]."""

    if profile is None or profile.strategy == "none":
        return 0.0

    checks: list[float] = []
    if profile.preferred_motifs:
        hits = sum(1 for motif in profile.preferred_motifs if motif in text)
        checks.append(hits / len(profile.preferred_motifs))
    if profile.avoid_motifs:
        misses = sum(1 for motif in profile.avoid_motifs if motif not in text)
        checks.append(misses / len(profile.avoid_motifs))
    tail_score = _tail_length_score(text, profile.tail_length)
    if profile.tail_length:
        checks.append(tail_score)

    if not checks:
        return 0.0
    return round(max(0.0, min(1.0, sum(checks) / len(checks))), 4)


def score_record_against_condition(record: dict[str, str], profile: GenerationCondition | None) -> float:
    text = "".join(
        [
            record.get("smiles", ""),
            record.get("head_fragment", ""),
            record.get("linker_fragment", ""),
            record.get("tail_fragment", ""),
        ]
    )
    return score_text_against_condition(text, profile)


def _balanced_pairs(text: str, open_char: str, close_char: str) -> bool:
    depth = 0
    for char in text:
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _ring_digit_score(text: str) -> float:
    digits = [d for d in text if d.isdigit()]
    if not digits:
        return 1.0
    counts = Counter(digits)
    even = sum(1 for count in counts.values() if count % 2 == 0)
    return even / len(counts)


def score_smiles_quality(smiles: str) -> float:
    """Cheap SMILES-likeness score that works without RDKit.

    This is deliberately conservative and only checks surface syntax. Real
    chemical validity should still be measured with RDKit when available.
    """

    text = str(smiles or "").strip()
    if not text:
        return 0.0

    checks: list[float] = []
    checks.append(1.0 if _balanced_pairs(text, "(", ")") else 0.0)
    checks.append(1.0 if _balanced_pairs(text, "[", "]") else 0.0)
    checks.append(_ring_digit_score(text))
    checks.append(1.0 if "C" in text or "N" in text or "O" in text else 0.0)
    checks.append(1.0 if len(text) <= 160 else max(0.0, 1.0 - (len(text) - 160) / 160))

    # Penalize obvious token collisions from character-level sampling.
    bad_patterns = ["==", "@@", "]]", "[[", "))", "((", "\\\\", "//"]
    penalty = min(0.6, 0.1 * sum(1 for pattern in bad_patterns if pattern in text))
    score = max(0.0, (sum(checks) / len(checks)) - penalty)
    return round(min(1.0, score), 4)


def annotate_candidate_quality(
    smiles: str,
    profile: GenerationCondition | None,
) -> dict[str, float]:
    condition_score = score_text_against_condition(smiles, profile)
    quality_score = score_smiles_quality(smiles)
    combined = (0.55 * quality_score) + (0.45 * condition_score)
    return {
        "condition_score": round(condition_score, 4),
        "quality_score": round(quality_score, 4),
        "candidate_score": round(combined, 4),
    }

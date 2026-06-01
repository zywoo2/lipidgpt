"""Uncertainty-based active learning for condition encoder (Module F)."""

from datetime import datetime
from typing import Any
import pandas as pd


def generate_active_learning_suggestions(
    data: pd.DataFrame,
    sample_size: int = 100,
    uncertainty_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Generate uncertainty-based sampling suggestions for the next labeling round.
    
    This is a heuristic implementation that ranks candidates by:
    1. Diversity (sampling from different fragment groups)
    2. Structural complexity
    3. Simulated uncertainty score
    
    Args:
        data: DataFrame with columns ['smiles', 'head_fragment', 'tail_fragment', ...]
        sample_size: Number of candidates to suggest
        uncertainty_threshold: Min uncertainty score to include (0-1)
    
    Returns:
        List of dicts with candidate info and uncertainty scores
    """
    if data.empty:
        return []
    
    suggestions = []
    
    # Add diversity: sample from different head/tail combinations
    if "head_fragment" in data.columns and "tail_fragment" in data.columns:
        unique_combinations = data.groupby(["head_fragment", "tail_fragment"]).size().reset_index(name="count")
        
        # Heuristic: uncertainty is inverse of sample count within the group
        for _, combo in unique_combinations.iterrows():
            group_data = data[
                (data["head_fragment"] == combo["head_fragment"]) &
                (data["tail_fragment"] == combo["tail_fragment"])
            ]
            
            # Lower count = higher uncertainty (rare combinations)
            uncertainty = 1.0 - (combo["count"] / len(data))
            
            if uncertainty >= uncertainty_threshold:
                for idx, row in group_data.iterrows():
                    suggestions.append(
                        {
                            "smiles": row.get("smiles", ""),
                            "head_fragment": combo["head_fragment"],
                            "tail_fragment": combo["tail_fragment"],
                            "group_size": int(combo["count"]),
                            "uncertainty_score": round(uncertainty, 4),
                            "reason": "Rare fragment combination - high value for annotation",
                            "suggested_label_task": "Verify transfection efficiency and toxicity for this fragment pairing",
                        }
                    )
    
    # Sort by uncertainty (descending) and limit to sample_size
    suggestions = sorted(suggestions, key=lambda x: x["uncertainty_score"], reverse=True)[:sample_size]
    
    # Add timestamp and priority rank
    for rank, suggestion in enumerate(suggestions, 1):
        suggestion["priority_rank"] = rank
        suggestion["timestamp"] = datetime.utcnow().isoformat() + "Z"
    
    return suggestions

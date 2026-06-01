import pandas as pd

from src.active_learning.uncertainty_sampling import generate_active_learning_suggestions


def test_generate_active_learning_suggestions_returns_ranked_candidates() -> None:
    data = pd.DataFrame(
        {
            "smiles": ["CCN", "CCO", "CCC", "CCCl"],
            "head_fragment": ["H1", "H1", "H2", "H3"],
            "tail_fragment": ["T1", "T1", "T2", "T3"],
        }
    )

    suggestions = generate_active_learning_suggestions(
        data=data,
        sample_size=10,
        uncertainty_threshold=0.5,
    )

    assert len(suggestions) > 0
    assert suggestions[0]["priority_rank"] == 1
    assert "uncertainty_score" in suggestions[0]
    assert "smiles" in suggestions[0]

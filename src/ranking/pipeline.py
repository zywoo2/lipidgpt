def run_ranking(cfg: dict) -> None:
    """Placeholder for multi-objective ranking and recommendation."""
    w = cfg.get("ranking", {})
    print(
        "Step E: ranking placeholder "
        f"(agile={w.get('weight_agile')}, md={w.get('weight_md')}, "
        f"synth={w.get('weight_synth')}, novelty={w.get('weight_novelty')})"
    )

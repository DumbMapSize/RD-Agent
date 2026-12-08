"""Cross-sectional diagnostics shared by evaluation and feedback."""

import numpy as np
import pandas as pd


def topk_label_diagnostic(scores: pd.Series, labels: pd.Series, topk: int) -> pd.DataFrame:
    scores = scores.replace([np.inf, -np.inf], np.nan)
    labels = labels.reindex(scores.index).replace([np.inf, -np.inf], np.nan)
    finite = scores.dropna()
    ranks = finite.groupby(level="datetime").rank(ascending=False, method="min")
    ties = finite.groupby([finite.index.get_level_values("datetime"), finite]).transform("size")
    # Fractional boundary ties avoid choosing stocks by index order or future labels.
    weights = ((topk - ranks + 1) / ties).clip(0, 1)
    selected_labels = labels.reindex(weights.index)
    covered_weight = weights.where(selected_labels.notna(), 0).groupby(level="datetime").sum()
    top_mean = (weights * selected_labels).groupby(level="datetime").sum(min_count=1) / covered_weight
    excess = top_mean - labels.groupby(level="datetime").mean()
    enough_scores = finite.groupby(level="datetime").size() >= topk
    return pd.DataFrame({
        "excess_label": excess.where(enough_scores.reindex(excess.index, fill_value=False)),
        "label_coverage": covered_weight.reindex(excess.index, fill_value=0) / topk,
    })

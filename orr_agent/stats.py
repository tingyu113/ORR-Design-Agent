"""Group comparisons that treat papers, not table rows, as the independent unit."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


BOOTSTRAP_ROUNDS = 4000
MIN_PAPERS = 3
MIN_STRATUM_ROWS = 5


def bh_fdr(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; missing entries stay missing."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    if valid.size == 0:
        return adjusted
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * valid.size / np.arange(1, valid.size + 1)
    adjusted[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return adjusted


def bootstrap_median_diff(a, b, rounds: int = BOOTSTRAP_ROUNDS, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of median(a) - median(b)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    resampled_a = np.median(rng.choice(a, size=(rounds, a.size)), axis=1)
    resampled_b = np.median(rng.choice(b, size=(rounds, b.size)), axis=1)
    low, high = np.percentile(resampled_a - resampled_b, [2.5, 97.5])
    return float(low), float(high)


def adjust_for_strata(frame: pd.DataFrame, mask: pd.Series, column: str, strata: list[str]) -> pd.Series:
    """Subtract the control-arm median of each stratum from every value.

    Sparse strata fall back to the medium baseline, then to the whole control arm,
    so a factor is never compared against a stratum with almost no controls.
    """
    controls = frame.loc[~mask]
    fallback = controls[column].median()
    medium_baseline = controls.groupby("medium")[column].median()
    baseline = frame["medium"].map(medium_baseline).fillna(fallback)
    if strata:
        grouped = controls.groupby(strata)[column].agg(["median", "count"])
        dense = grouped.loc[grouped["count"] >= MIN_STRATUM_ROWS, "median"]
        keys = pd.MultiIndex.from_frame(frame[strata]) if len(strata) > 1 else frame[strata[0]]
        matched = pd.Series(dense.reindex(keys).to_numpy(), index=frame.index)
        baseline = matched.fillna(baseline)
    return frame[column] - baseline


def compare_papers(treated: pd.DataFrame, control: pd.DataFrame, column: str, seed: int = 0) -> dict:
    """Median difference between per-paper medians, with interval and rank test."""
    a = treated.groupby("paper_id")[column].median().to_numpy()
    b = control.groupby("paper_id")[column].median().to_numpy()
    result = {
        "rows_treated": int(len(treated)),
        "rows_control": int(len(control)),
        "papers_treated": int(a.size),
        "papers_control": int(b.size),
        "effect": None,
        "ci95": None,
        "p": None,
    }
    if a.size < MIN_PAPERS or b.size < MIN_PAPERS:
        return result
    low, high = bootstrap_median_diff(a, b, seed=seed)
    result.update(
        effect=float(np.median(a) - np.median(b)),
        ci95=[low, high],
        p=float(stats.mannwhitneyu(a, b).pvalue),
    )
    return result


def within_paper_pairs(frame: pd.DataFrame, mask: pd.Series, column: str) -> dict:
    """Treated minus control inside each paper and medium; the strongest control available."""
    keys = ["paper_id", "medium"]
    treated = frame.loc[mask].groupby(keys)[column].median()
    control = frame.loc[~mask].groupby(keys)[column].median()
    deltas = (treated - control).dropna()
    result = {
        "pairs": int(deltas.size), "positive": int((deltas > 0).sum()), "pairs_from_curated": 0,
        "median_delta": None, "p": None,
    }
    if deltas.size:
        result["median_delta"] = float(deltas.median())
        curated = frame.groupby(keys)["source"].agg(lambda values: (values == "curated").any())
        result["pairs_from_curated"] = int(curated.reindex(deltas.index).sum())
    if (deltas != 0).sum() >= 5:
        result["p"] = float(stats.wilcoxon(deltas[deltas != 0]).pvalue)
    return result


def describe(values: pd.Series) -> dict:
    """Plain distribution summary for one group."""
    values = values.dropna()
    if values.empty:
        return {"n": 0}
    q25, median, q75 = values.quantile([0.25, 0.5, 0.75])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(values.min()),
        "max": float(values.max()),
    }

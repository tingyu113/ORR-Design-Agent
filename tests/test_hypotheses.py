import numpy as np
import pandas as pd

from orr_agent import stats
from orr_agent.hypotheses import METRICS, build_factors, cohort, grade, scan
from orr_agent.tools import standing


E12 = METRICS["e12"]


def synthetic(effects: dict[str, float], papers: int = 60, seed: int = 3) -> pd.DataFrame:
    """Papers with a Fe or Co site, optionally doped, each with a control and a doped sample."""
    rng = np.random.default_rng(seed)
    dopants = list(effects)
    rows = []
    for paper in range(papers):
        metal = "Fe" if paper % 2 else "Co"
        base = 0.86 if metal == "Fe" else 0.82
        dopant = dopants[paper % len(dopants)]
        for sample, extra in (("control", ""), ("doped", f",{dopant}")):
            shift = effects[dopant] if extra else 0.0
            for replicate in range(2):
                rows.append({
                    "record_id": f"{paper}-{sample}-{replicate}",
                    "source": "digcat" if paper % 4 else "curated",
                    "paper_id": f"p{paper}",
                    "formula": f"{metal}N4{dopant if extra else ''}",
                    "subtype": "Single atom catalysts",
                    "text": "",
                    "elements": f"{metal},N,C{extra}",
                    "metal_center": metal,
                    "medium": "alkaline",
                    "e12": base + shift + rng.normal(0, 0.012),
                    "h2o2_pct": np.nan,
                    "sac_tier": "likely",
                    "is_duplicate": False,
                })
    return pd.DataFrame(rows)


def by_factor(result):
    return {row["factor"]: row for row in result["factors"]}


def test_scan_follows_the_data_whichever_element_wins():
    frame = cohort(synthetic({"S": 0.08, "Cl": -0.05, "P": 0.0}), E12)
    rows = by_factor(scan(frame, E12))
    assert rows["element:S"]["direction"] == "favourable"
    assert rows["element:Cl"]["direction"] == "unfavourable"
    assert rows["element:P"]["direction"] == "no_clear_difference"
    assert rows["element:S"]["effect"] > 60 and rows["element:Cl"]["effect"] < -30


def test_flipping_the_signs_flips_the_conclusion():
    frame = cohort(synthetic({"S": -0.05, "Cl": 0.08, "P": 0.0}), E12)
    rows = by_factor(scan(frame, E12))
    assert rows["element:Cl"]["direction"] == "favourable"
    assert rows["element:S"]["direction"] == "unfavourable"


def test_ranking_within_a_kind_follows_the_data_not_a_favourite():
    up = scan(cohort(synthetic({"S": 0.08, "Cl": -0.05, "P": 0.0}), E12), E12)
    down = scan(cohort(synthetic({"S": -0.05, "Cl": 0.08, "P": 0.0}), E12), E12)
    assert standing(up, "element:S")["rank_within_kind"] <= 2
    assert standing(up, "element:Cl")["rank_within_kind"] is None
    assert standing(down, "element:Cl")["rank_within_kind"] <= 2
    assert standing(down, "element:S")["rank_within_kind"] is None


def test_no_favourable_rank_is_given_without_a_claimed_difference():
    result = scan(cohort(synthetic({"S": 0.0, "Cl": 0.0, "P": 0.0}), E12), E12)
    assert standing(result, "element:Cl")["favourable_rank"] is None


def test_random_labels_do_not_produce_strong_claims():
    frame = cohort(synthetic({"S": 0.0, "Cl": 0.0, "P": 0.0}), E12)
    grades = {row["factor"]: row["grade"] for row in scan(frame, E12)["factors"]}
    assert all(grades[f"element:{symbol}"] not in ("strong", "moderate") for symbol in ("S", "Cl", "P"))


def test_metal_effect_is_not_credited_to_a_dopant():
    """A dopant found only on the better metal must not inherit that metal's advantage."""
    frame = synthetic({"S": 0.0}, papers=60)
    fe_only = frame[(frame["metal_center"] == "Fe") | ~frame["elements"].str.contains("S")]
    rows = by_factor(scan(cohort(fe_only, E12), E12))
    assert abs(rows["element:S"]["effect"]) < 15


def test_each_family_is_tested_like_any_other_factor():
    names = set(build_factors(cohort(synthetic({"S": 0.0, "Cl": 0.0}), E12)))
    assert {"family:group-16", "family:group-17", "family:3d-metal", "structure:dual-atom"} <= names


def test_duplicates_and_low_tiers_stay_out_of_the_cohort():
    frame = synthetic({"S": 0.0})
    frame.loc[0, "is_duplicate"] = True
    frame.loc[1, "sac_tier"] = "possible"
    assert len(cohort(frame, E12)) == len(frame) - 2
    assert len(cohort(frame, E12, include_possible=True)) == len(frame) - 1


def test_grade_is_symmetric_in_direction():
    template = {
        "p": 0.001, "q": 0.01,
        "within_paper": {"pairs": 10, "positive": 9, "median_delta": 40.0, "p": 0.01},
        "digcat_only": {"effect": 30.0, "ci95": [10.0, 50.0]},
    }
    up = {**template, "effect": 40.0, "ci95": [20.0, 60.0]}
    down = {
        **template, "effect": -40.0, "ci95": [-60.0, -20.0],
        "within_paper": {"pairs": 10, "positive": 1, "median_delta": -40.0, "p": 0.01},
        "digcat_only": {"effect": -30.0, "ci95": [-50.0, -10.0]},
    }
    assert grade(up) == grade(down) == "strong"


def test_bh_fdr_matches_hand_calculation():
    adjusted = stats.bh_fdr([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adjusted[:3], [0.03, 0.04, 0.04])
    assert np.isnan(adjusted[3])


def test_paper_is_the_unit_not_the_row():
    treated = pd.DataFrame({"paper_id": ["a"] * 100 + ["b", "c"], "v": [1.0] * 100 + [0.0, 0.0]})
    control = pd.DataFrame({"paper_id": ["x", "y", "z"], "v": [0.0, 0.0, 0.0]})
    assert stats.compare_papers(treated, control, "v")["effect"] == 0.0

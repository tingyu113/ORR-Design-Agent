"""Enumerate candidate design factors from the data and rank them with one neutral procedure.

Every factor goes through the same test, and none is named here as a favourite: elements come
from the Elements column, families are listed side by side, structural factors come from text.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import zlib

import numpy as np
import pandas as pd

from orr_agent.classify import COHORT_TIERS, EXTENDED_TIERS
from orr_agent.config import Settings
from orr_agent.elements import DOPANT_FAMILIES, METAL_FAMILIES, NON_METALS
from orr_agent.stats import adjust_for_strata, bh_fdr, compare_papers, within_paper_pairs


SCOPES = ("all", "alkaline", "acid")
SKIP_ELEMENTS = {"C", "N", "H"}
MIN_ROWS = 8
ALPHA = 0.05
PAIR_AGREEMENT = 0.7
MIN_PAIRS = 5


@dataclass(frozen=True)
class Metric:
    column: str
    label: str
    unit: str
    scale: float
    better: int
    ylim: tuple[float, float] | None


METRICS = {
    "e12": Metric("e12", "Half-wave potential (V vs. RHE)", "mV", 1000.0, 1, (0.4, 1.1)),
    "h2o2": Metric("h2o2_pct", "H2O2 yield (%)", "pct-point", 1.0, -1, None),
}

STRUCTURE_PATTERNS = {
    "dual-atom": r"dual[\s-]?atom|diatomic|dual single|binary single",
    "framework-derived": r"\b(?:MOF|COF|ZIF)\b|metal[\s-]organic framework",
    "non-nitrogen-coordination": r"other elemental coordination",
    "axial-ligand": r"\baxial",
    "defect-or-vacancy": r"defect|vacanc",
    "nanotube-support": r"\bCNTs?\b|nanotube",
    "graphene-support": r"graphene|\brGO\b",
    "porous-carbon": r"porous|mesopor|hollow",
}


@dataclass(frozen=True)
class Factor:
    name: str
    kind: str
    mask: pd.Series

    @property
    def strata(self) -> list[str]:
        return ["medium"] if self.kind == "metal" else ["medium", "metal_center"]


def cohort(records: pd.DataFrame, metric: Metric, scope: str = "all", include_possible: bool = False) -> pd.DataFrame:
    """De-duplicated rows of the analysis cohort that have a value for the metric."""
    tiers = EXTENDED_TIERS if include_possible else COHORT_TIERS
    keep = records["sac_tier"].isin(tiers) & ~records["is_duplicate"] & records[metric.column].notna()
    if scope != "all":
        keep &= records["medium"] == scope
    return records.loc[keep].copy()


def element_sets(frame: pd.DataFrame) -> pd.Series:
    return frame["elements"].map(lambda value: set(value.split(",")) - {""})


def build_factors(frame: pd.DataFrame) -> dict[str, Factor]:
    """Every candidate factor present in the frame."""
    sets = element_sets(frame)
    factors: dict[str, Factor] = {}
    present = set().union(*sets) - SKIP_ELEMENTS if len(sets) else set()
    for symbol in sorted(present):
        kind = "dopant" if symbol in NON_METALS else "metal"
        name = f"element:{symbol}"
        factors[name] = Factor(name, kind, sets.map(lambda members: symbol in members))

    for kind, families in (("metal", METAL_FAMILIES), ("dopant", DOPANT_FAMILIES)):
        for family, members in families.items():
            name = f"family:{family}"
            wanted = set(members)
            factors[name] = Factor(name, kind, sets.map(lambda present: bool(present & wanted)))

    text = frame["subtype"] + " " + frame["formula"] + " " + frame["text"]
    for label, pattern in STRUCTURE_PATTERNS.items():
        name = f"structure:{label}"
        factors[name] = Factor(name, "structure", text.str.contains(pattern, case=False, regex=True))
    factors["structure:multi-metal"] = Factor(
        "structure:multi-metal", "structure", frame["metal_center"].str.contains("+", regex=False)
    )
    return factors


def _presented(result: dict, metric: Metric) -> dict:
    """Express an effect in the display unit."""
    effect = result["effect"]
    return {
        "rows": result["rows_treated"],
        "papers": result["papers_treated"],
        "control_rows": result["rows_control"],
        "control_papers": result["papers_control"],
        "effect": None if effect is None else round(effect * metric.scale, 1),
        "ci95": None if result["ci95"] is None else [round(value * metric.scale, 1) for value in result["ci95"]],
        "p": result["p"],
    }


def evaluate(frame: pd.DataFrame, factor: Factor, metric: Metric) -> dict:
    """Paper-level effect adjusted for the strata, the same for every factor."""
    seed = zlib.crc32(factor.name.encode())
    adjusted = frame.assign(_adjusted=adjust_for_strata(frame, factor.mask, metric.column, factor.strata))
    return _presented(
        compare_papers(adjusted.loc[factor.mask], adjusted.loc[~factor.mask], "_adjusted", seed=seed),
        metric,
    )


def direction_of(row: dict, metric: Metric) -> str:
    """The grade decides whether a difference is claimed at all, the sign only which way."""
    if row["grade"] in ("none", "insufficient"):
        return "no_clear_difference"
    return "favourable" if np.sign(row["effect"]) == metric.better else "unfavourable"


def cautions(row: dict) -> list[str]:
    """Reasons to read a factor's result carefully, whatever its direction."""
    notes = []
    if row["curated_share"] > 0.5:
        notes.append(f"{round(row['curated_share'] * 100)}% of its rows come from the hand-curated table")
    if row["digcat_only"]["effect"] is None:
        notes.append(f"only {row['digcat_only']['rows']} rows outside the hand-curated table, no independent check")
    pairs = row["within_paper"]
    if pairs["pairs"] < MIN_PAIRS:
        notes.append(f"only {pairs['pairs']} within-paper comparisons")
    if pairs["pairs"] and pairs["pairs_from_curated"] / pairs["pairs"] > 0.5:
        notes.append(f"{pairs['pairs_from_curated']} of {pairs['pairs']} within-paper comparisons come from the hand-curated table")
    return notes


def grade(row: dict) -> str:
    """Evidence grade from the same criteria for every factor, in either direction."""
    if row["effect"] is None:
        return "insufficient"
    separated = row["ci95"][0] > 0 or row["ci95"][1] < 0
    if not (row["q"] is not None and row["q"] < ALPHA and separated):
        return "suggestive" if row["p"] < ALPHA else "none"

    sign = np.sign(row["effect"])
    pairs = row["within_paper"]
    agreeing = pairs["positive"] if sign > 0 else pairs["pairs"] - pairs["positive"]
    paired = (
        pairs["pairs"] >= MIN_PAIRS
        and agreeing / pairs["pairs"] >= PAIR_AGREEMENT
        and pairs["p"] is not None
        and pairs["p"] < ALPHA
    )
    digcat = row["digcat_only"]
    independent = (
        digcat["effect"] is not None
        and np.sign(digcat["effect"]) == sign
        and (digcat["ci95"][0] > 0 or digcat["ci95"][1] < 0)
    )
    return "strong" if paired and independent else "moderate"


def scan(frame: pd.DataFrame, metric: Metric) -> dict:
    """Test every factor with enough rows and rank the outcome."""
    rows, skipped = [], []
    digcat_frame = frame[frame["source"] == "digcat"]
    digcat_factors = build_factors(digcat_frame)

    for name, factor in build_factors(frame).items():
        treated, controls = int(factor.mask.sum()), int((~factor.mask).sum())
        if treated < MIN_ROWS or controls < MIN_ROWS:
            skipped.append({"factor": name, "rows": treated})
            continue
        row = {"factor": name, "kind": factor.kind, **evaluate(frame, factor, metric)}
        row["within_paper"] = within_paper_pairs(frame, factor.mask, metric.column)
        if row["within_paper"]["median_delta"] is not None:
            row["within_paper"]["median_delta"] = round(row["within_paper"]["median_delta"] * metric.scale, 1)
        row["curated_share"] = round(float((frame.loc[factor.mask, "source"] == "curated").mean()), 2)
        counterpart = digcat_factors.get(name)
        row["digcat_only"] = (
            evaluate(digcat_frame, counterpart, metric)
            if counterpart is not None and int(counterpart.mask.sum()) >= MIN_ROWS
            else {"rows": 0 if counterpart is None else int(counterpart.mask.sum()), "effect": None, "ci95": None, "p": None}
        )
        rows.append(row)

    adjusted = bh_fdr([np.nan if row["p"] is None else row["p"] for row in rows])
    for row, q in zip(rows, adjusted):
        row["q"] = None if np.isnan(q) else float(q)
        row["grade"] = grade(row)
        row["direction"] = direction_of(row, metric)
        row["cautions"] = cautions(row)

    order = {"strong": 0, "moderate": 1, "suggestive": 2, "none": 3, "insufficient": 4}
    rows.sort(key=lambda row: (order[row["grade"]], -abs(row["effect"] or 0)))
    return {
        "metric": metric.column,
        "unit": metric.unit,
        "cohort_rows": int(len(frame)),
        "cohort_papers": int(frame["paper_id"].nunique()),
        "tested": len(rows),
        "skipped_small": skipped,
        "factors": rows,
    }


def tier_fingerprint(records: pd.DataFrame) -> str:
    return hashlib.sha1("".join(records["sac_tier"]).encode()).hexdigest()[:10]


def cached_scan(settings: Settings, records: pd.DataFrame, manifest: dict, metric_key: str,
                scope: str, include_possible: bool) -> dict:
    """Scan results keyed by data, rules and verification state."""
    metric = METRICS[metric_key]
    label = "extended" if include_possible else "cohort"
    key = f"{manifest['data_version']}_{tier_fingerprint(records)}_{metric_key}_{scope}_{label}"
    path = settings.processed_dir / f"scan_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = scan(cohort(records, metric, scope, include_possible), metric)
    result.update(scope=scope, include_possible=include_possible, data_version=manifest["data_version"])
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def factor_mask(frame: pd.DataFrame, name: str) -> Factor:
    """Look a factor up by name, raising a helpful error when it is not in the frame."""
    factors = build_factors(frame)
    if name not in factors:
        available = sorted(key for key in factors if not key.startswith("element:"))
        raise ValueError(f"Unknown factor {name!r}. Use element:<Symbol> or one of {available}")
    return factors[name]


def text_mentions(frame: pd.DataFrame, pattern: str) -> pd.Series:
    return frame["text"].str.contains(re.compile(pattern, re.I), regex=True)

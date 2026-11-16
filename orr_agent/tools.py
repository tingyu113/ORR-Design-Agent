"""The typed tools the agent may call. There is deliberately no tool that runs code."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Any, Callable
import uuid
import zlib

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from orr_agent import cp2k, dft, literature, structures
from orr_agent.classify import COHORT_TIERS
from orr_agent.config import Settings
from orr_agent.data import load_records
from orr_agent.elements import DOPANT_FAMILIES, FAMILY_LABELS, METAL_FAMILIES, element_properties
from orr_agent.hypotheses import (
    METRICS, SCOPES, build_factors, cached_scan, cohort, element_sets, evaluate, factor_mask,
)
from orr_agent.plots import distribution_figure
from orr_agent.stats import describe, within_paper_pairs


MAX_ROWS = 50
QUOTE_LIMIT = 220
MIN_FIGURE_ROWS = 3
MAX_FIGURES = 3
MAX_TASKS = 6
MAX_FOLLOW_UPS = 2
# relax and single_point run VASP; orbitals runs a CP2K single point for the frontier orbitals.
CALCULATIONS = (*structures.CALCULATIONS, "orbitals")
CP2K_SETTINGS = {"engine": "CP2K", "functional": "RPBE", "vdw": "D3(BJ)", "basis": "DZVP-MOLOPT-SR-GTH", "cutoff_ry": "400"}
APPROVAL_NOTE = (
    "Each task waits for a person to approve or reject it, one by one or the whole batch at once, in the "
    "interface. You cannot approve or start a task; say that the tasks are waiting for approval. A follow-up "
    "step starts only after the step before it has finished."
)
INCAR_PARAM = {
    "type": "object",
    "additionalProperties": {"type": ["string", "number", "boolean"]},
    "description": "INCAR changes for this calculation, e.g. {\"NELM\": 200}; only a fixed list of keys is accepted",
}
FACTOR_KINDS = ("metal", "dopant", "structure")
BROAD_TOOLS = ("dataset_overview", "list_factors", "scan_factors")
FOCUS_TOOLS = ("focus_report",)
PROVENANCE_FIELDS = {"curated_share", "cautions", "digcat_only", "pairs_from_curated", "rows_with_factor_by_source"}
DFT_NOTE = (
    "HOCO and LUCO are crystal orbital energies. Write HOCO and LUCO, never HOMO or LUMO. "
    "Where a result names its spin channel, say which channel a value or gap comparison uses."
)
SPARSE_NOTE = (
    "These members have records, but too few to test, shown as rows per member. They are not absent "
    "from the data. Leave them out unless asked, and never say they are absent or have no data."
)
EFFECT_DEFINITION = (
    "Difference between per-paper medians, after subtracting the control median of the same medium "
    "and, for non-metal factors, the same metal centre. Not a regression coefficient."
)
STANDING_FIELDS = (
    "rows", "papers", "effect", "ci95", "q", "grade", "direction",
    "curated_share", "within_paper", "digcat_only", "cautions",
)

TEXT_MOTIFS = {
    "axial": r"\baxial",
    "in-plane": r"in[\s-]plane|planar",
    "second shell": r"second(?:ary)?[\s-](?:coordination[\s-])?shell|long[\s-]range|microenvironment",
    "doping": r"\bdop(?:ed|ing|ant)\b",
    "vacancy or defect": r"vacanc|defect",
    "coordination": r"\bcoordinat",
}

METRIC_PARAM = {"type": "string", "enum": list(METRICS), "description": "e12 = half-wave potential, h2o2 = H2O2 yield"}
SCOPE_PARAM = {"type": "string", "enum": list(SCOPES), "description": "Electrolyte medium; all adjusts for medium"}
POSSIBLE_PARAM = {"type": "boolean", "description": "Also include the 'possible' tier as a sensitivity check"}
FACTOR_PARAM = {"type": "string", "description": "Factor name from scan_factors or list_factors, e.g. element:<Symbol>"}
ELEMENTS_PARAM = {"type": "array", "items": {"type": "string"}}
PROVENANCE_PARAM = {
    "type": "boolean",
    "description": "Add data-source and coverage details. Set it only when the person asks about data sources or reliability",
}


REGISTRY: dict[str, dict] = {}


def tool(description: str, properties: dict | None = None, required: list[str] | None = None) -> Callable:
    """Register a Toolbox method together with the schema the model sees."""
    def register(function: Callable) -> Callable:
        REGISTRY[function.__name__] = {
            "type": "function",
            "function": {
                "name": function.__name__,
                "description": description,
                "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
            },
        }
        return function
    return register


def without_provenance(value: Any) -> Any:
    """Drop data-source details, which answers carry only on request."""
    if isinstance(value, dict):
        return {key: without_provenance(item) for key, item in value.items() if key not in PROVENANCE_FIELDS}
    if isinstance(value, list):
        return [without_provenance(item) for item in value]
    return value


def _tested(by_scope: dict) -> dict:
    return {scope: entry for scope, entry in by_scope.items() if entry["grade"] != "insufficient"}


def without_sparse(report: dict) -> dict:
    """Leave media and members with too few rows to test out of the default report."""
    members = {
        symbol: {**entry, "by_scope": _tested(entry["by_scope"])}
        for symbol, entry in report["members"].items()
        if _tested(entry["by_scope"])
    }
    by_scope = _tested(report["by_scope"])
    distributions = {scope: entry for scope, entry in report["distributions"].items() if scope in by_scope}
    untested = {
        symbol: max(item.get("rows", 0) for item in entry["by_scope"].values())
        for symbol, entry in report["members"].items()
        if symbol not in members
    }
    return {
        **report, "by_scope": by_scope, "members": members, "distributions": distributions,
        "members_not_tested": untested, "members_not_tested_note": SPARSE_NOTE,
    }


def group_labels(factor: str) -> tuple[str, str]:
    """Axis labels for the two arms of a comparison."""
    kind, name = factor.split(":", 1)
    if kind == "family":
        label = FAMILY_LABELS.get(name, name)
        return label, f"Non-{label.lower()}"
    return f"With {name}", f"Without {name}"


def figure_title(spec, scope: str) -> str:
    base = f"{spec.label.split(' (')[0]} distributions"
    return base if scope == "all" else f"{base} ({scope})"


def favourable_rows(scan: dict, kind: str | None = None) -> list[dict]:
    """Favourable factors in ranked order, optionally of one kind."""
    return [row for row in scan["factors"] if row["direction"] == "favourable" and kind in (None, row["kind"])]


def standing(scan: dict, factor: str) -> dict:
    """One factor's result in a scan, with its position overall, among favourable factors and in its kind."""
    for position, row in enumerate(scan["factors"], start=1):
        if row["factor"] == factor:
            favourable = [item["factor"] for item in favourable_rows(scan)]
            same_kind = [item["factor"] for item in favourable_rows(scan, row["kind"])]
            return {
                "rank": position,
                "of": scan["tested"],
                "kind": row["kind"],
                "favourable_rank": favourable.index(factor) + 1 if factor in favourable else None,
                "favourable_total": len(favourable),
                "rank_within_kind": same_kind.index(factor) + 1 if factor in same_kind else None,
                **{key: row[key] for key in STANDING_FIELDS},
            }
    rows = next((item["rows"] for item in scan["skipped_small"] if item["factor"] == factor), 0)
    return {"rank": None, "of": scan["tested"], "rows": rows, "grade": "insufficient", "note": "too few rows to test"}


def has_elements(frame: pd.DataFrame, elements: list[str], mode: str) -> pd.Series:
    """Exact element match; a substring test would confuse F with Fe."""
    wanted = set(elements)
    sets = element_sets(frame)
    if mode == "all":
        return sets.map(lambda present: wanted <= present)
    return sets.map(lambda present: bool(wanted & present))


class Toolbox:
    def __init__(self, settings: Settings, run_dir: Path, kind: str | None = None):
        self.settings = settings
        self.run_dir = run_dir
        self.kind = kind
        self.records, self.manifest = load_records(settings)
        self.figures: list[dict] = []
        self.tasks: list[str] = []

    def _in_scope(self, chosen) -> None:
        """A question limited to one kind of factor cannot be answered with another kind."""
        if self.kind and chosen.kind != self.kind:
            raise ValueError(f"{chosen.name} is a {chosen.kind} factor and this question covers {self.kind} factors only")

    @classmethod
    def schemas(cls, focused: bool = False) -> list[dict]:
        """A focused session gets the topic report in place of the broad survey tools."""
        hidden = BROAD_TOOLS if focused else FOCUS_TOOLS
        return [schema for name, schema in REGISTRY.items() if name not in hidden]

    def call(self, name: str, arguments: dict) -> dict:
        if name not in REGISTRY:
            return {"error": f"Unknown tool: {name}"}
        try:
            return getattr(self, name)(**arguments)
        except (ValueError, TypeError, KeyError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    @tool("Size, provenance, quality-control counts and known limits of the dataset.")
    def dataset_overview(self) -> dict:
        records = self.records
        usable = records[records["e12"].notna() & ~records["is_duplicate"]]
        return {
            "data_version": self.manifest["data_version"],
            "rows": int(len(records)),
            "papers": int(records["paper_id"].nunique()),
            "rows_by_source": records["source"].value_counts().to_dict(),
            "e12_quality": records["e12_qc"].value_counts().to_dict(),
            "h2o2_quality": records["h2o2_qc"].value_counts().to_dict(),
            "duplicate_rows": int(records["is_duplicate"].sum()),
            "usable_e12_rows_by_sac_tier": usable["sac_tier"].value_counts().to_dict(),
            "usable_e12_rows_by_medium": usable["medium"].value_counts().to_dict(),
            "analysis_cohort_tiers": list(COHORT_TIERS),
            "tier_meaning": {
                "confirmed": "free text was checked and a verbatim quote supports atomic dispersion",
                "likely": "explicit single-atom label or M-Nx site, not checked against a source",
                "possible": "M-N-C material with no evidence of atomic dispersion either way",
                "mixed": "single-atom signal together with particles or a second phase",
            },
            "limits": [
                "no atomic structure files are linked to the records",
                "no column measures adsorption energy, charge distribution, PZC or interfacial field",
                "rows from different papers differ in loading, rotation rate and protocol",
            ],
        }

    @tool(
        "Count and list records with exact element matching. Use for any question about what the database holds.",
        {
            "elements_all": {**ELEMENTS_PARAM, "description": "Records must contain all of these"},
            "elements_any": {**ELEMENTS_PARAM, "description": "Records must contain at least one of these"},
            "elements_none": {**ELEMENTS_PARAM, "description": "Records must contain none of these"},
            "medium": {"type": "string", "enum": ["alkaline", "acid", "neutral", "unknown"]},
            "sac_tiers": {"type": "array", "items": {"type": "string"}, "description": "Restrict to these tiers"},
            "source": {"type": "string", "enum": ["digcat", "curated"]},
            "formula_contains": {"type": "string"},
            "only_with_e12": {"type": "boolean"},
            "group_by": {"type": "string", "enum": ["year", "medium", "metal_center", "sac_tier", "source", "type"]},
            "limit": {"type": "integer", "description": f"Rows to return, at most {MAX_ROWS}"},
        },
    )
    def query_records(self, elements_all: list[str] | None = None, elements_any: list[str] | None = None,
                      elements_none: list[str] | None = None, medium: str | None = None,
                      sac_tiers: list[str] | None = None, source: str | None = None,
                      formula_contains: str | None = None, only_with_e12: bool = False,
                      group_by: str | None = None, limit: int = 10) -> dict:
        frame = self.records[~self.records["is_duplicate"]]
        if elements_all:
            frame = frame[has_elements(frame, elements_all, "all")]
        if elements_any:
            frame = frame[has_elements(frame, elements_any, "any")]
        if elements_none:
            frame = frame[~has_elements(frame, elements_none, "any")]
        if medium:
            frame = frame[frame["medium"] == medium]
        if sac_tiers:
            frame = frame[frame["sac_tier"].isin(sac_tiers)]
        if source:
            frame = frame[frame["source"] == source]
        if formula_contains:
            frame = frame[frame["formula"].str.contains(formula_contains, case=False, regex=False)]
        if only_with_e12:
            frame = frame[frame["e12"].notna()]

        fields = ["record_id", "formula", "elements", "medium", "electrolyte", "e12", "h2o2_pct", "doi", "sac_tier", "sac_reason"]
        rows = frame[fields].head(min(limit, MAX_ROWS)).astype(object)
        result = {
            "total": int(len(frame)),
            "papers": int(frame["paper_id"].nunique()),
            "rows": rows.where(rows.notna(), None).to_dict("records"),
        }
        if group_by:
            result["groups"] = {str(key): int(value) for key, value in frame[group_by].value_counts().sort_index().items()}
        return result

    @tool(
        "Show how individual records were sorted into evidence tiers, with the reason or quote behind each.",
        {
            "tiers": {"type": "array", "items": {"type": "string"}},
            "factor": FACTOR_PARAM,
            "limit": {"type": "integer", "description": f"Rows to return, at most {MAX_ROWS}"},
        },
    )
    def audit_tiers(self, tiers: list[str] | None = None, factor: str | None = None, limit: int = 15) -> dict:
        frame = self.records[~self.records["is_duplicate"] & self.records["e12"].notna()].copy()
        if factor:
            frame = frame[factor_mask(frame, factor).mask]
        counts = frame["sac_tier"].value_counts().to_dict()
        if tiers:
            frame = frame[frame["sac_tier"].isin(tiers)]
        fields = ["record_id", "formula", "source", "sac_tier", "sac_reason"]
        return {"rows_by_tier": counts, "rows": frame[fields].head(min(limit, MAX_ROWS)).to_dict("records")}

    @tool(
        "List every candidate factor in the analysis cohort with its row count.",
        {"metric": METRIC_PARAM, "scope": SCOPE_PARAM, "include_possible": POSSIBLE_PARAM},
    )
    def list_factors(self, metric: str = "e12", scope: str = "all", include_possible: bool = False) -> dict:
        frame = cohort(self.records, METRICS[metric], scope, include_possible)
        return {
            "cohort_rows": int(len(frame)),
            "factors": {
                name: int(factor.mask.sum())
                for name, factor in build_factors(frame).items()
                if self.kind in (None, factor.kind)
            },
        }

    @tool(
        "Test every candidate factor with one identical procedure and rank them by evidence. "
        "Effects are paper-level medians adjusted for medium and, for non-metal factors, metal centre, "
        "with Benjamini-Hochberg correction. Call this before naming any design direction.",
        {
            "metric": METRIC_PARAM, "scope": SCOPE_PARAM, "include_possible": POSSIBLE_PARAM,
            "top": {"type": "integer", "description": "Factors to return per direction"},
            "show_provenance": PROVENANCE_PARAM,
        },
    )
    def scan_factors(self, metric: str = "e12", scope: str = "all", include_possible: bool = False,
                     top: int = 8, show_provenance: bool = False) -> dict:
        result = cached_scan(self.settings, self.records, self.manifest, metric, scope, include_possible)
        rows = [row for row in result["factors"] if self.kind in (None, row["kind"])]
        claimed = [row for row in rows if row["grade"] in ("strong", "moderate", "suggestive")]
        summary = {
            **{key: result[key] for key in ("metric", "unit", "scope", "include_possible", "cohort_rows", "cohort_papers", "tested", "data_version")},
            "grade_meaning": {
                "strong": "survives correction and is supported within papers and across data sources",
                "moderate": "survives correction, without the full support of a strong grade",
                "suggestive": "uncorrected signal only",
                "none": "no difference detected, which is not proof of no effect",
            },
            "favourable": [row for row in claimed if row["direction"] == "favourable"][:top],
            "favourable_by_kind": {
                kind: [
                    {key: row[key] for key in ("factor", "rows", "papers", "effect", "ci95", "grade")}
                    for row in favourable_rows(result, kind)
                ][:top]
                for kind in ((self.kind,) if self.kind else FACTOR_KINDS)
            },
            "unfavourable": [row for row in claimed if row["direction"] == "unfavourable"][:top],
            "no_clear_difference": [
                {"factor": row["factor"], "rows": row["rows"], "effect": row["effect"], "ci95": row["ci95"]}
                for row in rows if row["direction"] == "no_clear_difference"
            ][:top],
            "too_few_rows_to_test": len(result["skipped_small"]),
        }
        return summary if show_provenance else without_provenance(summary)

    @tool(
        "Compare records with and without one factor: distributions, adjusted paper-level effect, "
        "within-paper pairs, breakdowns and how the cohort was screened.",
        {
            "factor": FACTOR_PARAM, "metric": METRIC_PARAM, "scope": SCOPE_PARAM, "include_possible": POSSIBLE_PARAM,
            "metal": {"type": "string", "description": "Restrict to records containing this metal"},
            "plot": {"type": "boolean", "description": "Write a distribution figure"},
            "show_provenance": PROVENANCE_PARAM,
        },
        ["factor"],
    )
    def compare_factor(self, factor: str, metric: str = "e12", scope: str = "all",
                       include_possible: bool = False, metal: str | None = None, plot: bool = False,
                       show_provenance: bool = False) -> dict:
        spec = METRICS[metric]
        frame = cohort(self.records, spec, scope, include_possible)
        if metal:
            frame = frame[has_elements(frame, [metal], "any")].copy()
        chosen = factor_mask(frame, factor)
        self._in_scope(chosen)
        column = spec.column
        treated, control = frame.loc[chosen.mask], frame.loc[~chosen.mask]

        digcat = frame[frame["source"] == "digcat"]
        digcat_factor = factor_mask(digcat, factor) if len(digcat) else None
        pairs = within_paper_pairs(frame, chosen.mask, column)
        if pairs["median_delta"] is not None:
            pairs["median_delta"] = round(pairs["median_delta"] * spec.scale, 1)

        result: dict[str, Any] = {
            "factor": factor,
            "metric": column,
            "unit_of_effect": spec.unit,
            "effect_definition": EFFECT_DEFINITION,
            "scope": scope,
            "metal_filter": metal,
            "groups": {"with_factor": describe(treated[column]), "without_factor": describe(control[column])},
            "adjusted_paper_level_effect": evaluate(frame, chosen, spec),
            "within_paper": pairs,
            "digcat_only": evaluate(digcat, digcat_factor, spec) if digcat_factor is not None else None,
            "rows_with_factor_by_source": treated["source"].value_counts().to_dict(),
            "rows_with_factor_by_medium": treated["medium"].value_counts().to_dict(),
            "rows_with_factor_by_metal": treated["metal_center"].value_counts().head(6).to_dict(),
            "screening_of_rows_with_factor": self._screening(factor, spec),
        }
        if metric == "h2o2":
            result["h2o2_potentials_v"] = describe(frame["h2o2_v"])
        if plot and len(self.figures) < MAX_FIGURES and len(treated) >= 3 and len(control) >= 3:
            if self._worth_plotting(factor, metric, scope, include_possible):
                result["figure"] = self._figure(factor, spec, treated, control, scope)
        return result if show_provenance else without_provenance(result)

    def _worth_plotting(self, factor: str, metric: str, scope: str, include_possible: bool) -> bool:
        """A question about one kind of factor shows figures only for what its answer claims."""
        if not self.kind:
            return True
        scan = cached_scan(self.settings, self.records, self.manifest, metric, scope, include_possible)
        return any(row["factor"] == factor and row["direction"] != "no_clear_difference" for row in scan["factors"])

    def _screening(self, factor: str, spec) -> dict:
        """How many rows carrying the factor sit in each evidence tier."""
        frame = self.records[~self.records["is_duplicate"] & self.records[spec.column].notna()]
        chosen = factor_mask(frame.copy(), factor)
        return frame.loc[chosen.mask.to_numpy(), "sac_tier"].value_counts().to_dict()

    def _figure(self, factor: str, spec, treated: pd.DataFrame, control: pd.DataFrame, scope: str) -> dict:
        with_factor, without_factor = group_labels(factor)
        groups = {with_factor: treated[spec.column].to_numpy(), without_factor: control[spec.column].to_numpy()}
        return self._save_figure(groups, spec, scope, f"{factor}_{spec.column}_{scope}")

    def _save_figure(self, groups: dict, spec, scope: str, name: str) -> dict:
        stem = self.run_dir / "figures" / re.sub(r"[^A-Za-z0-9]+", "_", name)
        files = distribution_figure(groups, spec.label, figure_title(spec, scope), stem, spec.ylim)
        self.figures.append(files)
        return files

    @tool(
        "One compact report on a factor the person chose to focus on: its result and rank in every medium, "
        "each member element, how the records describe it, and recorded DFT results. Writes figures.",
        {
            "factor": FACTOR_PARAM, "metric": METRIC_PARAM,
            "figure_scope": {**SCOPE_PARAM, "description": "Medium shown in the figures"},
            "show_provenance": PROVENANCE_PARAM,
        },
        ["factor"],
    )
    def focus_report(self, factor: str, metric: str = "e12", figure_scope: str = "alkaline",
                     show_provenance: bool = False) -> dict:
        report = self._focus_report(factor, metric, figure_scope)
        return report if show_provenance else without_provenance(without_sparse(report))

    def _focus_report(self, factor: str, metric: str, figure_scope: str) -> dict:
        spec = METRICS[metric]
        name = factor.split(":", 1)[1]
        members = {**METAL_FAMILIES, **DOPANT_FAMILIES}.get(name, ())
        scans = {scope: cached_scan(self.settings, self.records, self.manifest, metric, scope, False) for scope in SCOPES}

        distributions = {}
        for scope in SCOPES:
            frame = cohort(self.records, spec, scope)
            chosen = build_factors(frame).get(factor)
            if chosen is not None:
                distributions[scope] = {
                    "with_factor": describe(frame.loc[chosen.mask, spec.column]),
                    "without_factor": describe(frame.loc[~chosen.mask, spec.column]),
                }

        context = self.interpret_factor(factor, metric)
        report = {
            "factor": factor,
            "metric": spec.column,
            "unit_of_effect": spec.unit,
            "effect_definition": EFFECT_DEFINITION,
            "by_scope": {scope: standing(scan, factor) for scope, scan in scans.items()},
            "distributions": distributions,
            "members": {
                symbol: {
                    "properties": element_properties([symbol])[symbol],
                    "by_scope": {scope: standing(scan, f"element:{symbol}") for scope, scan in scans.items()},
                }
                for symbol in members
            },
            **{key: context[key] for key in (
                "rank_correlation_with_effect", "rows_with_text", "rows_total",
                "text_motifs", "dft_results", "dft_note", "not_measured",
            )},
        }

        if self.figures:
            return report

        frame = cohort(self.records, spec, figure_scope)
        chosen = factor_mask(frame, factor)
        report["figures"] = [self._figure(factor, spec, frame.loc[chosen.mask], frame.loc[~chosen.mask], figure_scope)]
        factors = build_factors(frame)
        groups = {
            symbol: frame.loc[factors[f"element:{symbol}"].mask, spec.column].to_numpy()
            for symbol in members
            if f"element:{symbol}" in factors and int(factors[f"element:{symbol}"].mask.sum()) >= MIN_FIGURE_ROWS
        }
        if len(groups) >= 2:
            groups[group_labels(factor)[1]] = frame.loc[~chosen.mask, spec.column].to_numpy()
            report["figures"].append(self._save_figure(groups, spec, figure_scope, f"{factor}_members_{spec.column}_{figure_scope}"))
        return report

    @tool(
        "Collect what the data can say about one factor: its members' effects next to tabulated element "
        "properties, what the record text says about how it is built in, and recorded DFT results.",
        {"factor": FACTOR_PARAM, "metric": METRIC_PARAM, "scope": SCOPE_PARAM},
        ["factor"],
    )
    def interpret_factor(self, factor: str, metric: str = "e12", scope: str = "all") -> dict:
        spec = METRICS[metric]
        frame = cohort(self.records, spec, scope)
        chosen = factor_mask(frame, factor)
        self._in_scope(chosen)
        family = factor.split(":", 1)[1]
        members = {**METAL_FAMILIES, **DOPANT_FAMILIES}.get(family, (family,) if factor.startswith("element:") else ())

        table, untested = [], {}
        factors = build_factors(frame)
        for symbol in members:
            name = f"element:{symbol}"
            rows = int(factors[name].mask.sum()) if name in factors else 0
            if rows >= 3:
                table.append({"element": symbol, **evaluate(frame, factors[name], spec), **(element_properties([symbol])[symbol] or {})})
            elif rows:
                untested[symbol] = rows

        trends = {}
        rated = [row for row in table if row["effect"] is not None and "electronegativity_ev" in row]
        if len(rated) >= 3:
            for key in ("electronegativity_ev", "covalent_radius_pm", "polarizability_au"):
                rho = scipy_stats.spearmanr([row[key] for row in rated], [row["effect"] for row in rated]).statistic
                trends[key] = round(float(rho), 2)

        treated = frame.loc[chosen.mask]
        motifs = {}
        for motif, pattern in TEXT_MOTIFS.items():
            hits = treated[treated["text"].str.contains(pattern, case=False, regex=True)]
            motifs[motif] = {"rows": int(len(hits)), "quotes": [self._quote(row, pattern) for row in hits.head(2).to_dict("records")]}

        return {
            "factor": factor,
            "scope": scope,
            "members": table,
            "members_not_tested": untested,
            "members_not_tested_note": SPARSE_NOTE,
            "rank_correlation_with_effect": {
                "values": trends,
                "note": (
                    f"Spearman over {len(rated)} members. Too few points to support a trend or a mechanism; do not cite it as one."
                    if trends else "fewer than 3 members with an effect"
                ),
            },
            "rows_with_text": int((treated["text"].str.len() > 20).sum()),
            "rows_total": int(len(treated)),
            "text_motifs": motifs,
            "dft_results": dft.recorded_results(self.settings.dft_dir),
            "dft_note": DFT_NOTE,
            "not_measured": "The dataset has no direct measurement of mechanism; any mechanism is a hypothesis.",
        }

    @staticmethod
    def _quote(row: dict, pattern: str) -> dict:
        match = re.search(pattern, row["text"], re.I)
        start = max(0, match.start() - 90)
        return {"record_id": row["record_id"], "formula": row["formula"], "text": row["text"][start:start + QUOTE_LIMIT]}

    @tool(
        "Tabulated electronegativity (Rahm, Zeng and Hoffmann 2019, eV per electron), covalent radius and polarizability.",
        {"symbols": {**ELEMENTS_PARAM, "description": "Element symbols"}},
        ["symbols"],
    )
    def element_properties(self, symbols: list[str]) -> dict:
        return element_properties(symbols)

    @tool(
        "Search the local literature library. Returns passages with title and DOI.",
        {"query": {"type": "string"}},
        ["query"],
    )
    def search_literature(self, query: str) -> dict:
        return literature.search(self.settings, query)

    @tool("List the converged structures that DFT models can be built from, with their metal and ligands.")
    def list_dft_templates(self) -> dict:
        return {"templates": structures.list_templates(self.settings.dft_dir)}

    @tool(
        "Plan DFT calculations as one batch. Each model is a template with optional edits, or start_from an "
        "existing task to continue from its final structure. relax and single_point run VASP with the template's "
        "settings plus any allowed INCAR changes; orbitals runs a CP2K single point that gives the frontier "
        "orbitals (HOCO, LUCO) and their pictures. Follow-up steps in 'then' each start from the final structure "
        "of the step before. Every task waits for a person to approve it in the interface; nothing runs until then.",
        {
            "question": {"type": "string", "description": "What the calculations should distinguish"},
            "rationale": {"type": "string", "description": "Which data observation motivates them"},
            "calculation": {"type": "string", "enum": list(CALCULATIONS), "description": "First step for every model"},
            "models": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "template": {"type": "string", "description": "Template name from list_dft_templates"},
                        "start_from": {"type": "string", "description": "Task id to continue from, instead of a template; no edits"},
                        "metal": {"type": "string", "description": "Element on the metal site; omit to keep the template's"},
                        "axial": {
                            "type": "string",
                            "description": "Ligand below the metal: an element symbol, OH, or none to remove it; omit to keep the template's",
                        },
                        "adsorbate": {"type": "string", "enum": [*structures.ADSORBATES, "none"], "description": "Species bound above the metal"},
                        "incar": INCAR_PARAM,
                        "moments": {
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                            "description": "Initial magnetic moment per element, e.g. {\"Co\": 1}; omit to start from the converged state",
                        },
                        "multiplicity": {"type": "integer", "description": "Spin multiplicity for orbitals; omit to take it from the converged moment"},
                    },
                },
                "description": f"One entry per model, at most {MAX_TASKS}",
            },
            "then": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"calculation": {"type": "string", "enum": list(CALCULATIONS)}, "incar": INCAR_PARAM},
                    "required": ["calculation"],
                },
                "description": f"Follow-up steps for every model, at most {MAX_FOLLOW_UPS}, e.g. a single point after a relaxation",
            },
        },
        ["question", "rationale", "calculation", "models"],
    )
    def propose_dft_task(self, question: str, rationale: str, calculation: str, models: list[dict],
                         then: list[dict] | None = None) -> dict:
        steps = [{"calculation": calculation, "incar": None}, *(then or [])]
        if len(steps) > MAX_FOLLOW_UPS + 1:
            raise ValueError(f"At most {MAX_FOLLOW_UPS} follow-up steps")
        for step in steps:
            if step.get("calculation") not in CALCULATIONS:
                raise ValueError(f"calculation must be one of {', '.join(CALCULATIONS)}")
        if "orbitals" in [step["calculation"] for step in steps[:-1]]:
            raise ValueError("An orbitals step does not change the structure, so it can only be the last step")
        batch_id = uuid.uuid4().hex[:8]
        planned = []
        created = len(self.tasks)
        try:
            for spec in models[:MAX_TASKS]:
                model = self._model(spec)
                parent = model["depends_on"]
                for number, step in enumerate(steps):
                    changes = spec.get("incar") if number == 0 else step.get("incar")
                    entry = self._plan_step(model, question, rationale, step["calculation"], changes, batch_id, parent)
                    planned.append({key: entry.get(key) for key in (
                        "task_id", "label", "calculation", "engine", "depends_on", "incar_changes", "initial_moments",
                        "moments_source", "multiplicity", "multiplicity_source", "edits", "structure", "settings") if key in entry})
                    parent = entry["task_id"]
        except Exception:
            # A plan that fails part way leaves nothing behind, so half a batch never waits for approval.
            for task_id in self.tasks[created:]:
                shutil.rmtree(dft.task_dir(self.settings.dft_dir, task_id), ignore_errors=True)
            del self.tasks[created:]
            raise
        return {
            "batch_id": batch_id,
            "tasks": planned,
            "status": "awaiting_approval",
            "skipped_models": max(0, len(models) - MAX_TASKS),
            "note": APPROVAL_NOTE,
        }

    def _model(self, spec: dict) -> dict:
        """The structure a model starts from: a template with edits, or an existing task's structure."""
        edits = {key: spec[key] for key in ("metal", "axial", "adsorbate") if spec.get(key)}
        explicit = spec.get("moments") or {}
        if spec.get("start_from"):
            if edits:
                raise ValueError("start_from continues a task's structure as it is; edits apply to templates only")
            source = dft.read_task(self.settings.dft_dir, spec["start_from"])
            if source.get("engine") == "cp2k":
                raise ValueError("An orbitals task leaves the structure as it was; start from the VASP task before it")
            folder = dft.task_dir(self.settings.dft_dir, source["task_id"])
            atoms = structures.read_poscar(folder / "POSCAR")
            moments, _ = structures.starting_moments(folder, atoms, explicit)
            return {
                "template": source["template"], "edits": source["edits"], "label": source["label"],
                "atoms": atoms, "metal_index": source["metal_index"],
                "structure": source["structure"], "kpoints": (folder / "KPOINTS").read_text(encoding="utf-8"),
                "depends_on": source["task_id"], "explicit_moments": bool(explicit),
                "moments": {**source.get("initial_moments", {}), **moments},
                "moments_source": "set for this task" if explicit else f"the converged state of task {source['task_id']}",
                "multiplicity": spec.get("multiplicity"),
            }
        if not spec.get("template"):
            raise ValueError("Each model needs a template or start_from")
        folder = structures.template_dir(self.settings.dft_dir, spec["template"])
        atoms, metal_index = structures.build(folder, **edits)
        described = structures.describe(atoms)
        moments, source = structures.starting_moments(folder, atoms, explicit)
        return {
            "template": spec["template"], "edits": edits,
            "label": described["formula"] + (f" *{described['adsorbate']}" if described["adsorbate"] else ""),
            "atoms": atoms, "metal_index": metal_index, "structure": described,
            "kpoints": (folder / "KPOINTS").read_text(encoding="utf-8"), "depends_on": None,
            "explicit_moments": bool(explicit), "moments": moments, "moments_source": source,
            "multiplicity": spec.get("multiplicity"),
        }

    def _plan_step(self, model: dict, question: str, rationale: str, calculation: str, changes: dict | None,
                   batch_id: str, depends_on: str | None) -> dict:
        if calculation == "orbitals":
            return self._plan_orbitals(model, question, rationale, changes, batch_id, depends_on)
        template_incar = (structures.template_dir(self.settings.dft_dir, model["template"]) / "INCAR").read_text(encoding="utf-8")
        incar = structures.incar_text(template_incar, model["atoms"], calculation, changes, model["moments"])
        # A follow-up planned here starts from its parent's converged moments, which the runner fills in.
        follows = depends_on is not None and depends_on != model["depends_on"]
        entry = dft.create_task(
            self.settings.dft_dir,
            {
                "question": question, "rationale": rationale, "calculation": calculation, "batch_id": batch_id,
                "depends_on": depends_on, "incar_changes": structures.incar_changes(changes),
                "initial_moments": model["moments"], "explicit_moments": model["explicit_moments"],
                "moments_source": f"the converged state of task {depends_on}" if follows else model["moments_source"],
                "template": model["template"], "edits": model["edits"], "label": model["label"],
                "metal_index": model["metal_index"], "structure": model["structure"],
                "settings": structures.settings_summary(incar, model["kpoints"]),
            },
            {"POSCAR": structures.poscar_text(model["atoms"], model["label"]), "INCAR": incar, "KPOINTS": model["kpoints"]},
        )
        if depends_on is None:
            structures.preview(model["atoms"], dft.task_dir(self.settings.dft_dir, entry["task_id"]) / "preview.png",
                               f"{model['label']} · {calculation.replace('_', ' ')}")
        self.tasks.append(entry["task_id"])
        return entry

    def _plan_orbitals(self, model: dict, question: str, rationale: str, changes: dict | None,
                       batch_id: str, depends_on: str | None) -> dict:
        """A CP2K single point with the settings of the original orbital calculations."""
        if changes:
            raise ValueError("INCAR changes apply to VASP steps, not to an orbitals calculation")
        atoms = model["atoms"]
        symbols = atoms.get_chemical_symbols()
        explicit = model.get("multiplicity")
        if explicit:
            spin = int(explicit)
            if spin < 1 or (cp2k.electrons(symbols) - (spin - 1)) % 2:
                raise ValueError(f"Multiplicity {spin} does not fit {cp2k.electrons(symbols)} electrons")
            source = "set for this task"
        elif depends_on is not None:
            spin, source = cp2k.multiplicity(symbols, 0.0), f"the converged moment of task {depends_on}"
        elif not model["edits"] and model["moments_source"] == "template's converged state":
            total = sum(model["moments"].get(symbol, 0.0) for symbol in symbols)
            spin, source = cp2k.multiplicity(symbols, total), "the template's converged moments"
        else:
            spin, source = cp2k.multiplicity(symbols, 0.0), "the lowest spin the electron count allows"
        entry = dft.create_task(
            self.settings.dft_dir,
            {
                "question": question, "rationale": rationale, "calculation": "orbitals", "engine": "cp2k",
                "batch_id": batch_id, "depends_on": depends_on, "incar_changes": {},
                "multiplicity": spin, "multiplicity_source": source, "explicit_multiplicity": bool(explicit),
                "template": model["template"], "edits": model["edits"], "label": model["label"],
                "metal_index": model["metal_index"], "structure": model["structure"], "settings": dict(CP2K_SETTINGS),
            },
            {"POSCAR": structures.poscar_text(atoms, model["label"]), cp2k.INPUT_NAME: cp2k.orbital_input(atoms, spin)},
        )
        if depends_on is None:
            structures.preview(atoms, dft.task_dir(self.settings.dft_dir, entry["task_id"]) / "preview.png",
                               f"{model['label']} · frontier orbitals")
        self.tasks.append(entry["task_id"])
        return entry

    @tool(
        "Show the frontier orbitals of a finished orbitals task: HOCO and LUCO energies per spin, and their pictures.",
        {"task_id": {"type": "string"}},
        ["task_id"],
    )
    def show_orbitals(self, task_id: str) -> dict:
        entry = dft.read_task(self.settings.dft_dir, task_id)
        if entry.get("engine") != "cp2k":
            raise ValueError(f"Task {task_id} is not an orbitals calculation")
        if entry["status"] != "finished":
            raise ValueError(f"Task {task_id} is {entry['status']}; its orbitals are not available yet")
        folder = dft.task_dir(self.settings.dft_dir, task_id) / "results"
        for name in entry["results"].get("images", {}).values():
            self.figures.append({"png": str(folder / name)})
        return {
            "task_id": task_id, "label": entry["label"], "multiplicity": entry.get("multiplicity"),
            "frontier": entry["results"]["frontier"], "energy_ev": entry["results"].get("energy_ev"),
            "images_shown": sorted(entry["results"].get("images", {})),
            "note": "Orbital energies are Gamma-point eigenvalues from CP2K; the pictures are shown by the interface.",
        }

    @tool(
        "Store frontier-orbital energies that a person reports. Use only for values the user provided.",
        {
            "model": {"type": "string"},
            "hoco_ev": {"type": "number"},
            "luco_ev": {"type": "number"},
            "source": {"type": "string", "description": "Who reported it or where it comes from"},
            "task_id": {"type": "string"},
            "note": {"type": "string"},
        },
        ["model", "hoco_ev", "luco_ev", "source"],
    )
    def record_dft_result(self, model: str, hoco_ev: float, luco_ev: float, source: str,
                          task_id: str | None = None, note: str = "") -> dict:
        return dft.record_result(self.settings.dft_dir, model, hoco_ev, luco_ev, source, task_id, note)

    @tool(
        "Current status (awaiting approval, running, finished, ...) and results of DFT tasks. Status and results "
        "change over time, so call this again whenever they are asked about. Pass batch_id or task_ids to see only those.",
        {
            "batch_id": {"type": "string", "description": "Only the tasks of this batch"},
            "task_ids": {**ELEMENTS_PARAM, "description": "Only these tasks"},
        },
    )
    def list_dft(self, batch_id: str | None = None, task_ids: list[str] | None = None) -> dict:
        state = dft.list_state(self.settings.dft_dir)
        if batch_id or task_ids:
            wanted = set(task_ids or []) | {
                entry["task_id"] for entry in dft.model_tasks(self.settings.dft_dir) if batch_id and entry.get("batch_id") == batch_id
            }
            state = {
                "tasks": [task for task in state["tasks"] if task["task_id"] in wanted],
                "results": [result for result in state["results"] if result.get("task_id") in wanted],
            }
        return {"checked_at": dft.now(), **state}

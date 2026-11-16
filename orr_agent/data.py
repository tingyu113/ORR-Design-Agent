"""Turn the raw tables into one canonical, quality-controlled record table."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from orr_agent.classify import RULES_VERSION, classify_record, clean_elements, metals_of, normalize
from orr_agent.config import Settings


RAW_SOURCES = {"2026-05-02T05-42_export.csv": "digcat", "2.xlsx": "curated"}
RECORDS_FILE = "records.csv"
MANIFEST_FILE = "manifest.json"

E12_COLUMN = "Half-wave Potential (V/RHE)"
H2O2_COLUMN = "H2O2 faradaic Efficiency (%@V/RHE)"
E12_RANGE = (0.4, 1.1)

_NON_RHE = re.compile(r"Ag/AgCl|Hg/HgO|Hg/Hg2?Cl|\bSCE\b", re.I)
_NUMBER = r"\d+(?:\.\d+)?"
_PURE_NUMBER = re.compile(rf"^-?{_NUMBER}$")
_ANNOTATED_NUMBER = re.compile(rf"^({_NUMBER})\s*@")
_RANGE = re.compile(rf"({_NUMBER})\s*(?:-|~|to)\s*({_NUMBER})")


def parse_e12(value: object, note: object = None) -> tuple[float, str]:
    """Half-wave potential and its QC state; anything not clearly vs RHE stays out."""
    text = normalize(value)
    if not text or text.lower() in {"na", "nan"}:
        return np.nan, "missing"
    if _NON_RHE.search(text) or _NON_RHE.search(normalize(note)):
        return np.nan, "non_rhe"
    if _PURE_NUMBER.match(text):
        number = float(text)
    else:
        annotated = _ANNOTATED_NUMBER.match(text)
        if not annotated:
            return np.nan, "malformed"
        number = float(annotated.group(1))
    if not E12_RANGE[0] <= number <= E12_RANGE[1]:
        return np.nan, "out_of_range"
    return number, "ok"


def parse_h2o2(value: object) -> tuple[float, float, str]:
    """Split 'value@potential' into a yield, its potential and a QC state."""
    text = normalize(value)
    if not text or text.lower() in {"na", "nan"}:
        return np.nan, np.nan, "missing"
    head, _, tail = text.partition("@")
    head = re.sub(r"h2o2", "", head, flags=re.I)

    at_v = np.nan
    window = _RANGE.search(tail)
    single = re.search(_NUMBER, tail)
    if window:
        at_v = (float(window.group(1)) + float(window.group(2))) / 2
    elif single:
        at_v = float(single.group(0))

    window = _RANGE.search(head)
    number = re.search(_NUMBER, head)
    if not number:
        return np.nan, at_v, "qualitative"
    if head.lstrip().startswith(("<", "≤", ">", "≥")):
        return np.nan, at_v, "censored"
    if window:
        return (float(window.group(1)) + float(window.group(2))) / 2, at_v, "range_midpoint"
    return float(number.group(0)), at_v, "ok"


def parse_medium(electrolyte: object, ph: object = None) -> str:
    text = normalize(electrolyte).lower()
    compact = text.replace(" ", "")
    if re.search(r"koh|naoh|lioh|alkal", compact):
        return "alkaline"
    if re.search(r"hclo4|h2so4|h3po4|hcl(?!o)|acid", compact):
        return "acid"
    if re.search(r"pbs|phosphate|neutra|buffer|nacl|na2so4|k2so4", compact) or re.search(r"\bpb\b", text):
        return "neutral"
    value = pd.to_numeric(normalize(ph), errors="coerce")
    if pd.isna(value):
        return "unknown"
    return "alkaline" if value >= 11 else "acid" if value <= 3 else "neutral"


def paper_id(doi: object, contributor: object, row: int) -> str:
    """Stable paper key. Unpublished rows are grouped by contributor, not with each other."""
    value = normalize(doi).lower().replace(" ", "")
    value = re.sub(r"^https?://(dx\.)?doi\.org/", "", value)
    if not value or value == "nan":
        return f"row:{row}"
    if value == "unpublished":
        return f"unpublished:{normalize(contributor).lower() or row}"
    return value


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path, low_memory=False, dtype=str)
    return pd.read_excel(path, dtype=str)


def _canonical(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    for index, raw in enumerate(frame.to_dict("records")):
        elements, elements_suspect = clean_elements(raw.get("Elements"), raw.get("Formula"))
        metals = metals_of(elements)
        e12, e12_qc = parse_e12(raw.get(E12_COLUMN), raw.get("Note"))
        h2o2, h2o2_v, h2o2_qc = parse_h2o2(raw.get(H2O2_COLUMN))
        text = " ".join(
            normalize(raw.get(field)) for field in ("Structural Property", "Content", "Note")
        ).strip()
        year = pd.to_numeric(normalize(raw.get("Year")), errors="coerce")
        rows.append({
            "record_id": f"{source}:{index}",
            "source": source,
            "paper_id": paper_id(raw.get("DOI"), raw.get("Name"), index),
            "doi": normalize(raw.get("DOI")),
            "year": year if 1990 <= (year if year == year else 0) <= 2100 else np.nan,
            "formula": normalize(raw.get("Formula")),
            "type": normalize(raw.get("Type")),
            "subtype": normalize(raw.get("subType")),
            "elements": ",".join(elements),
            "elements_suspect": elements_suspect,
            "metal_center": "+".join(sorted(metals)) if metals else "none",
            "electrolyte": normalize(raw.get("Electrolytes")),
            "medium": parse_medium(raw.get("Electrolytes"), raw.get("pH")),
            "e12": e12,
            "e12_qc": e12_qc,
            "h2o2_pct": h2o2,
            "h2o2_v": h2o2_v,
            "h2o2_qc": h2o2_qc,
            "text": text,
        })
    return pd.DataFrame(rows)


def _mark_duplicates(frame: pd.DataFrame) -> pd.Series:
    """Repeated measurements inside a paper count once; curated rows keep their notes."""
    formula = frame["formula"].str.lower().str.replace(r"\s+", "", regex=True)
    key = frame["paper_id"] + "|" + formula + "|" + frame["medium"] + "|" + frame["e12"].round(3).astype(str)
    ranked = frame.assign(_key=key, _rank=(frame["source"] != "curated").astype(int)).sort_values("_rank", kind="stable")
    duplicated = ranked["_key"].duplicated() & ranked["e12"].notna()
    return duplicated.reindex(frame.index)


def build_records(settings: Settings) -> dict:
    """Rebuild data/processed from data/raw and return the manifest."""
    frames, files = [], {}
    for name, source in RAW_SOURCES.items():
        path = settings.raw_dir / name
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        frames.append(_canonical(_read_raw(path), source))

    records = pd.concat(frames, ignore_index=True)
    records["is_duplicate"] = _mark_duplicates(records)
    outcome = [classify_record(row) for row in records.to_dict("records")]
    records["sac_tier"] = [tier for tier, _ in outcome]
    records["sac_reason"] = [reason for _, reason in outcome]

    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:10]
    manifest = {
        "data_version": f"{digest}-r{RULES_VERSION}",
        "raw_files": files,
        "rows": int(len(records)),
        "e12_range": list(E12_RANGE),
    }
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(settings.processed_dir / RECORDS_FILE, index=False)
    (settings.processed_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_records(settings: Settings) -> tuple[pd.DataFrame, dict]:
    """Canonical records with any human or LLM verification applied on top."""
    manifest_path = settings.processed_dir / MANIFEST_FILE
    if not manifest_path.exists():
        build_records(settings)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = pd.read_csv(
        settings.processed_dir / RECORDS_FILE,
        low_memory=False,
        keep_default_na=False,
        na_values=[""],
        dtype={"elements": str, "metal_center": str, "text": str, "subtype": str, "doi": str},
    )
    for column in ("elements", "metal_center", "text", "subtype", "doi", "formula", "type", "electrolyte"):
        records[column] = records[column].fillna("")

    records["year"] = records["year"].astype("Int64")
    return _apply_verifications(records, settings.evidence_dir / "sac_verifications.jsonl"), manifest


def _apply_verifications(records: pd.DataFrame, path: Path) -> pd.DataFrame:
    """A verdict covers every row of that material with the same text, not only the row checked."""
    if not path.exists():
        return records
    tiers = {"single_atom": "confirmed", "not_single_atom": "excluded_verified"}
    source = records.set_index("record_id")
    keys = records["paper_id"] + "|" + records["formula"] + "|" + records["text"]
    verdicts: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["verdict"] in tiers and entry["record_id"] in source.index:
                row = source.loc[entry["record_id"]]
                verdicts[f"{row['paper_id']}|{row['formula']}|{row['text']}"] = entry
    matched = keys.map(verdicts)
    found = matched.notna()
    records.loc[found, "sac_tier"] = matched[found].map(lambda entry: tiers[entry["verdict"]])
    records.loc[found, "sac_reason"] = matched[found].map(lambda entry: f"quoted: {entry['quote'][:160]}")
    return records

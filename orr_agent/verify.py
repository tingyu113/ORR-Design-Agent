"""Check single-atom claims against each record's own free text.

The model must quote the text it relied on, and a quote that is not found verbatim is
discarded. Records without usable text stay at their keyword tier.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re

from openai import OpenAI
import pandas as pd

from orr_agent.classify import normalize
from orr_agent.config import Settings


PLACEHOLDER = re.compile(r"\bNA at\.%|\bat\.%|\bNA\b")
MIN_TEXT = 20
CANDIDATE_TIERS = ("likely", "possible", "mixed")
WORKERS = 6

SYSTEM_PROMPT = """You check whether an electrocatalyst record describes an atomically dispersed single-atom catalyst, judging only from the record text given.

Output one JSON object and nothing else:
{"verdict": "single_atom" | "not_single_atom" | "undetermined", "quote": "<one sentence or phrase copied verbatim from the record text>"}

Criteria:
- single_atom: the text states explicitly that the metal is present as isolated atoms or is atomically dispersed; dual-atom sites also belong here.
- not_single_atom: the text states explicitly that the active phase is particles, clusters, alloys or bulk compounds, or that atomic sites coexist with them.
- undetermined: the text does not state the dispersion explicitly. The quote is then an empty string.

The catalyst name itself is not evidence. Do not use knowledge from outside the text, and do not rewrite the quote."""


def usable_text(text: str) -> str:
    return normalize(PLACEHOLDER.sub(" ", text))


def candidates(records: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct material and text among records that could enter the cohort."""
    keep = records["sac_tier"].isin(CANDIDATE_TIERS) & ~records["is_duplicate"] & records["e12"].notna()
    frame = records.loc[keep].copy()
    frame["evidence_text"] = frame["text"].map(usable_text)
    frame = frame[frame["evidence_text"].str.len() >= MIN_TEXT]
    return frame.drop_duplicates(["paper_id", "formula", "evidence_text"])


def parse_verdict(reply: str, text: str) -> dict:
    """Strict reading of the reply. Anything unsupported becomes undetermined."""
    match = re.search(r"\{.*\}", reply or "", re.S)
    try:
        parsed = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        parsed = {}
    verdict = parsed.get("verdict")
    quote = normalize(parsed.get("quote") or "")
    if verdict not in ("single_atom", "not_single_atom") or not quote or quote.lower() not in text.lower():
        return {"verdict": "undetermined", "quote": ""}
    return {"verdict": verdict, "quote": quote}


def check_record(client: OpenAI, model: str, formula: str, text: str) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Catalyst name: {formula}\nRecord text: {text}"},
        ],
        max_tokens=2000,
        temperature=0,
    )
    return parse_verdict(response.choices[0].message.content, text)


def verify_records(settings: Settings, records: pd.DataFrame, limit: int | None = None) -> dict:
    """Run the check and append every outcome to the evidence file."""
    path = settings.evidence_dir / "sac_verifications.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["record_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}

    frame = candidates(records)
    frame = frame[~frame["record_id"].isin(done)]
    if limit:
        frame = frame.head(limit)

    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=120)
    rows = frame.to_dict("records")

    def work(row: dict) -> dict:
        verdict = check_record(client, settings.llm_model, row["formula"], row["evidence_text"])
        return {"record_id": row["record_id"], "formula": row["formula"], "text": row["evidence_text"], **verdict}

    with ThreadPoolExecutor(WORKERS) as pool:
        outcomes = list(pool.map(work, rows))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for outcome in outcomes:
            handle.write(json.dumps(outcome, ensure_ascii=False) + "\n")

    counts = pd.Series([outcome["verdict"] for outcome in outcomes], dtype=str).value_counts().to_dict()
    return {"checked": len(outcomes), "verdicts": counts}

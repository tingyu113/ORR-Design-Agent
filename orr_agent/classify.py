"""Evidence tiers for whether a record really is an atomically dispersed catalyst.

Keyword hits only ever reach "likely" or "possible". The tier "confirmed" is reserved
for records whose free text was checked and quoted, see verify.py.
"""

from __future__ import annotations

import re
import unicodedata

from orr_agent.elements import ALL_SYMBOLS, NON_METALS


RULES_VERSION = "4"

COHORT_TIERS = ("confirmed", "likely")
EXTENDED_TIERS = ("confirmed", "likely", "possible")

_METAL_TOKEN = r"Fe|Co|Ni|Mn|Cu|Zn|Mo|Ru|Rh|Ir|Pt|Pd|Sb|La|Y|Ce|Sn|Cr|V|W|Bi|In|Mg|Al|Ti|Nb|Ta|Zr|Hf|Gd|Er"

_EXPLICIT_SUBTYPE = re.compile(r"single[\s-]?atom|dual atom", re.I)
_EXPLICIT_TEXT = re.compile(r"single[\s-]?atom|\bSACs?\b|\bSAs\b|atomically[\s-]+dispers|isolated\s+(?:\w+\s+)?atoms?", re.I)
_SITE_FORMULA = re.compile(rf"(?<![A-Za-z0-9])(?:{_METAL_TOKEN})(?:-?N(?:x|X|\d)|1(?=[-/@]))")
_FORMULA_METAL = re.compile(rf"(?<![A-Za-z])({_METAL_TOKEN})(?![a-z])")
_MOLECULAR = re.compile(r"\b(?:Fe|Co|Ni|Mn|Cu|Zn)?Pc\b|phthalocyanine|porphyrin|molecular (?:model|catalyst)", re.I)
_THEORETICAL = re.compile(r"theoretical (?:only|model)|dft only", re.I)
_AGGREGATE = re.compile(r"nanoparticle|nano-?cluster|\bclusters?\b|nanocrystal|\balloy|\bcarbide|\bLDH\b|Fe3C|Co3O4|NPs\b")
_NEGATED = re.compile(r"(?:\bno\b|\bnot\b|without|free of|absence of|devoid of|rather than|instead of)[^.;]{0,40}$", re.I)
_NOT_SAC_TYPES = re.compile(r"Alloy|Platinum|Perovskite|-ides|2D_materials", re.I)


def normalize(text: object) -> str:
    """Fold subscripts, dashes and exotic spaces so patterns see one spelling."""
    if text is None or text != text:
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    for dash in "–—−‑‒":
        value = value.replace(dash, "-")
    return re.sub(r"\s+", " ", value).strip()


def has_aggregate(text: str) -> bool:
    """True when the text describes particles or clusters, ignoring negated mentions."""
    for match in _AGGREGATE.finditer(text):
        if not _NEGATED.search(text[max(0, match.start() - 60):match.start()]):
            return True
    return False


def split_elements(value: object) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[A-Z][a-z]?", normalize(value))))


def metals_of(elements: list[str]) -> list[str]:
    return [symbol for symbol in elements if symbol not in NON_METALS]


def clean_elements(value: object, formula: object) -> tuple[list[str], bool]:
    """Element list plus a flag for rows whose Elements field had to be repaired.

    An abbreviation typed letter by letter (PANI as P,A,N,I) leaves a token that is no
    element. On such rows a single-letter token must stand alone in the formula to count.
    Metals missing from Elements are recovered from the formula.
    """
    tokens = split_elements(value)
    formula = normalize(formula)
    valid = [token for token in tokens if token in ALL_SYMBOLS]
    suspect = len(valid) != len(tokens)
    if suspect:
        valid = [
            token for token in valid
            if len(token) == 2 or token in "CNO" or re.search(rf"(?<![A-Za-z]){token}(?![A-Za-z])", formula)
        ]
    if not metals_of(valid):
        recovered = [match for match in _FORMULA_METAL.findall(formula) if match not in valid]
        if recovered:
            valid += list(dict.fromkeys(recovered))
            suspect = True
    return valid, suspect


def classify_record(record: dict) -> tuple[str, str]:
    """Return (tier, reason) from structured fields and free text."""
    formula = normalize(record.get("formula"))
    subtype = normalize(record.get("subtype"))
    material = normalize(record.get("type"))
    free_text = normalize(record.get("text"))
    combined = f"{formula} {free_text}"
    metals = metals_of(split_elements(record.get("elements")))

    if _THEORETICAL.search(combined):
        return "excluded_theoretical", "text marks the record as theoretical"
    if not metals:
        return "excluded_metal_free", "no metal in Elements"

    explicit = _EXPLICIT_SUBTYPE.search(subtype) or _EXPLICIT_TEXT.search(combined)
    site = _SITE_FORMULA.search(formula)
    aggregate = has_aggregate(combined)

    if _MOLECULAR.search(formula) and not _EXPLICIT_SUBTYPE.search(subtype):
        return "excluded_molecular", "molecular catalyst without an atomically dispersed label"
    if explicit or site:
        if aggregate:
            return "mixed", "single-atom signal together with particles, clusters or a second phase"
        return "likely", "explicit label" if explicit else "M-Nx site in the formula"
    if aggregate:
        return "excluded_aggregate", "particles, clusters or a second phase without a single-atom signal"
    if "Metal-Nitrogen-Carbon" in material:
        return "possible", "M-N-C material with no explicit evidence of atomic dispersion"
    if _NOT_SAC_TYPES.search(material):
        return "excluded_other_type", f"material type {material}"
    return "unclear", "no usable signal"

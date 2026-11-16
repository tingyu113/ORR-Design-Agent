import pandas as pd
import pytest

import json

from orr_agent.classify import classify_record, clean_elements, has_aggregate
from orr_agent.data import _apply_verifications, parse_e12, parse_h2o2, parse_medium, paper_id


def test_a_verdict_reaches_every_row_of_the_same_material(tmp_path):
    frame = pd.DataFrame({
        "record_id": ["a", "b", "c"],
        "paper_id": ["p", "p", "p"],
        "formula": ["FeN4", "FeN4", "CoN4"],
        "text": ["t", "t", "t"],
        "sac_tier": ["likely"] * 3,
        "sac_reason": [""] * 3,
    })
    path = tmp_path / "v.jsonl"
    path.write_text(json.dumps({"record_id": "a", "verdict": "single_atom", "quote": "q"}) + "\n", encoding="utf-8")
    assert _apply_verifications(frame, path)["sac_tier"].tolist() == ["confirmed", "confirmed", "likely"]


@pytest.mark.parametrize("value,expected", [
    ("0.887", (0.887, "ok")),
    ("0.89@0.067", (0.89, "ok")),
    ("-0.485@Ag/AgCl", (None, "non_rhe")),
    ("-0.16(V vs. Ag/AgCl)", (None, "non_rhe")),
    ("0..48", (None, "malformed")),
    ("1.6", (None, "out_of_range")),
    ("", (None, "missing")),
])
def test_parse_e12(value, expected):
    number, state = parse_e12(value)
    assert state == expected[1]
    assert (number == expected[0]) if expected[0] is not None else number != number


def test_e12_note_declaring_another_reference_is_excluded():
    assert parse_e12("0.5", "Half-wave potential is measured vs Ag/AgCl")[1] == "non_rhe"


@pytest.mark.parametrize("value,pct,at_v,state", [
    ("11.6%@0.4", 11.6, 0.4, "ok"),
    ("48.9 @ 0.3", 48.9, 0.3, "ok"),
    ("5%@", 5.0, None, "ok"),
    ("2.5-6.25%@0.2-0.8", 4.375, 0.5, "range_midpoint"),
    ("<4%@0.3-0.8 V", None, 0.55, "censored"),
    ("low H2O2 yield@NA", None, None, "qualitative"),
    ("negligible@NA", None, None, "qualitative"),
])
def test_parse_h2o2(value, pct, at_v, state):
    got_pct, got_v, got_state = parse_h2o2(value)
    assert got_state == state
    assert got_pct == pytest.approx(pct) if pct is not None else got_pct != got_pct
    assert got_v == pytest.approx(at_v) if at_v is not None else got_v != got_v


@pytest.mark.parametrize("electrolyte,ph,medium", [
    ("0.1\xa0M\xa0KOH", None, "alkaline"),
    ("0.1 M HCLO4", None, "acid"),
    ("0.5 M H2SO4", None, "acid"),
    ("0.1M neutra PBS", None, "neutral"),
    ("alkaline synthetic seawater", None, "alkaline"),
    ("", "13", "alkaline"),
    ("", None, "unknown"),
])
def test_parse_medium(electrolyte, ph, medium):
    assert parse_medium(electrolyte, ph) == medium


def test_paper_id_keeps_unpublished_contributors_apart():
    assert paper_id(" https://doi.org/10.1/ABC ", "x", 1) == "10.1/abc"
    assert paper_id("Unpublished", "Li", 1) != paper_id("Unpublished", "Wang", 2)


def record(**fields):
    base = {"formula": "", "subtype": "", "type": "", "text": "", "elements": ""}
    return {**base, **fields}


@pytest.mark.parametrize("fields,tier", [
    ({"formula": "Fe-NP-Cl-C", "elements": "Fe,N,P,Cl,C", "subtype": "Single atom catalysts (FeN4)"}, "likely"),
    ({"formula": "FeN4/NC", "elements": "Fe,N,C"}, "likely"),
    ({"formula": "Fe-N-C", "elements": "Fe,N,C", "type": "Metal-Nitrogen-Carbon(CNT/graphene)"}, "possible"),
    ({"formula": "F-S-N-C", "elements": "F,S,N,C", "subtype": "Single atom catalysts"}, "excluded_metal_free"),
    ({"formula": "FePc/CNT", "elements": "Fe,N,C"}, "excluded_molecular"),
    ({"formula": "PtCo/C", "elements": "Pt,Co", "type": "Platinum/Precious_Group_Metal"}, "excluded_other_type"),
    ({"formula": "Fe-SA/NC", "elements": "Fe,N,C", "text": "single atoms plus Fe3C nanoparticles"}, "mixed"),
    ({"formula": "Fe-SA/NC", "elements": "Fe,N,C", "text": "single atoms without nanoparticles"}, "likely"),
])
def test_classify_record(fields, tier):
    assert classify_record(record(**fields))[0] == tier


def test_abbreviation_spelled_into_elements_does_not_create_false_dopants():
    elements, suspect = clean_elements("Co,P,A,N,I,C", "Co PANI/C")
    assert suspect and "I" not in elements and "P" not in elements and "Co" in elements


def test_metal_missing_from_elements_is_recovered_from_formula():
    assert clean_elements("C", "Pt/C(20%)") == (["C", "Pt"], True)
    assert clean_elements("F,S,N,C", "F-S-N-C") == (["F", "S", "N", "C"], False)


def test_valid_elements_are_left_alone():
    assert clean_elements("Fe,N,C,I", "Fe/I-N-CR") == (["Fe", "N", "C", "I"], False)


def test_co_doped_np_is_not_read_as_nanoparticles():
    assert not has_aggregate("Fe-NP-Cl-C")
    assert has_aggregate("Fe-NPs@N-HC")


def test_keyword_tiers_never_claim_confirmation():
    tiers = {classify_record(record(formula="FeN4", elements="Fe,N", subtype="Single atom catalysts"))[0]}
    assert "confirmed" not in tiers

from pathlib import Path

import numpy as np
import pytest

from orr_agent import literature
from orr_agent.config import ROOT, load_settings
from orr_agent.elements import element_properties
from orr_agent.plots import distribution_figure
from orr_agent.tools import Toolbox, group_labels, standing


pytestmark = pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="raw data not present")


@pytest.fixture(scope="module")
def toolbox(tmp_path_factory):
    return Toolbox(load_settings(), tmp_path_factory.mktemp("run"))


def test_focus_report_covers_every_medium_and_member(toolbox):
    report = toolbox.focus_report("family:group-17", show_provenance=True)
    assert set(report["by_scope"]) == {"all", "alkaline", "acid"}
    assert set(report["members"]) == {"F", "Cl", "Br", "I"}
    assert report["by_scope"]["alkaline"]["rank"] >= 1
    assert len(report["figures"]) == 2
    assert all(Path(figure["png"]).exists() and Path(figure["svg"]).exists() for figure in report["figures"])


def test_focus_report_treats_every_family_the_same(toolbox):
    assert set(toolbox.focus_report("family:group-16", show_provenance=True)["by_scope"]) == {"all", "alkaline", "acid"}


def test_groups_too_small_to_test_appear_only_on_request(toolbox):
    default = toolbox.focus_report("family:group-17")
    detailed = toolbox.focus_report("family:group-17", show_provenance=True)
    assert "Br" not in default["members"] and "insufficient" not in str(default["by_scope"])
    assert detailed["members"]["Br"]["by_scope"]["all"]["grade"] == "insufficient"


def test_sparse_members_are_never_reported_as_missing(toolbox):
    report = toolbox.focus_report("family:group-17")
    assert report["members_not_tested"]["Br"] == 1
    assert "not absent" in report["members_not_tested_note"]


def test_interpretation_gives_sparse_members_their_row_counts(toolbox):
    report = toolbox.interpret_factor("family:group-17", scope="alkaline")
    assert report["members_not_tested"] == {"Br": 1}
    assert "not absent" in report["members_not_tested_note"]


def test_literature_passages_carry_no_inline_markup():
    payload = {"results": [{"document_name": "a", "doi": "10.1/x", "matched_children": [{"content": "sp<sup>2</sup> carbon"}]}]}
    assert literature._hits(payload, 1)[0]["passage"] == "sp2 carbon"


def test_data_source_details_appear_only_on_request_and_grades_do_not_move(toolbox):
    hidden = toolbox.focus_report("family:group-17")
    shown = toolbox.focus_report("family:group-17", show_provenance=True)
    text = str(hidden)
    assert not [field for field in ("curated_share", "cautions", "digcat_only", "pairs_from_curated") if field in text]
    assert "curated_share" in str(shown)
    assert hidden["by_scope"]["alkaline"]["grade"] == shown["by_scope"]["alkaline"]["grade"]
    assert hidden["by_scope"]["alkaline"]["effect"] == shown["by_scope"]["alkaline"]["effect"]


def test_compare_and_scan_hide_data_source_details_by_default(toolbox):
    assert "digcat_only" not in str(toolbox.compare_factor("element:Fe"))
    assert "cautions" not in str(toolbox.scan_factors())
    assert "cautions" in str(toolbox.scan_factors(show_provenance=True))


def test_a_focused_session_swaps_the_survey_tools_for_the_report():
    focused = {schema["function"]["name"] for schema in Toolbox.schemas(focused=True)}
    broad = {schema["function"]["name"] for schema in Toolbox.schemas()}
    assert "focus_report" in focused and "scan_factors" not in focused
    assert "scan_factors" in broad and "focus_report" not in broad


def test_figures_are_capped_for_one_answer(tmp_path):
    box = Toolbox(load_settings(), tmp_path)
    box.focus_report("family:group-17")
    box.focus_report("family:group-17", figure_scope="all")
    for factor in ("element:Fe", "element:Co", "element:Ni"):
        box.compare_factor(factor, plot=True)
    assert len(box.figures) == 3


def test_a_dopant_question_cannot_reach_metal_or_structure_factors(tmp_path):
    box = Toolbox(load_settings(), tmp_path, kind="dopant")
    result = box.scan_factors(scope="alkaline", show_provenance=True)
    listed = [row["factor"] for key in ("favourable", "unfavourable", "no_clear_difference") for row in result[key]]
    assert listed and not [name for name in listed if name == "element:Fe" or name.startswith("structure:")]
    assert set(result["favourable_by_kind"]) == {"dopant"}
    assert "error" in box.call("compare_factor", {"factor": "element:Fe"})
    assert "error" in box.call("interpret_factor", {"factor": "structure:multi-metal"})
    assert "error" not in box.call("compare_factor", {"factor": "element:S"})


def test_a_dopant_question_plots_only_factors_with_a_claimed_difference(tmp_path):
    box = Toolbox(load_settings(), tmp_path, kind="dopant")
    assert "figure" not in box.compare_factor("element:S", scope="all", plot=True)
    assert "figure" in box.compare_factor("element:Cl", scope="alkaline", plot=True)


def test_every_tool_has_an_english_progress_label():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    missing = [schema["function"]["name"] for schema in Toolbox.schemas() + Toolbox.schemas(focused=True)
               if f'"{schema["function"]["name"]}":' not in source]
    assert not missing


def test_a_dopant_limit_does_not_change_any_result(tmp_path):
    open_box = Toolbox(load_settings(), tmp_path)
    limited_box = Toolbox(load_settings(), tmp_path, kind="dopant")
    limited = {row["factor"]: row for row in limited_box.scan_factors(scope="alkaline", top=50)["favourable"]}
    for row in open_box.scan_factors(scope="alkaline", top=50)["favourable"]:
        if row["factor"] in limited:
            assert row == limited[row["factor"]]


def test_orbital_terms_are_stated_with_the_results(toolbox):
    assert "never HOMO" in toolbox.focus_report("family:group-17")["dft_note"]


def test_figures_carry_no_sample_size(tmp_path):
    groups = {"Halogen": np.array([0.8, 0.85, 0.9]), "Non-halogen": np.array([0.7, 0.75, 0.8])}
    files = distribution_figure(groups, "Half-wave potential", "Distributions", tmp_path / "figure", (0.4, 1.1))
    text = Path(files["svg"]).read_text(encoding="utf-8")
    assert "Non-halogen" in text and "n = " not in text


def test_reports_say_what_the_effect_is(toolbox):
    assert "per-paper medians" in toolbox.focus_report("family:group-17")["effect_definition"]
    assert "per-paper medians" in toolbox.compare_factor("element:Fe")["effect_definition"]


def test_electronegativity_uses_the_binding_energy_scale():
    table = element_properties(["Cl", "O", "F", "Br", "I"])
    values = {symbol: entry["electronegativity_ev"] for symbol, entry in table.items()}
    assert values == {"Cl": 16.3, "O": 18.6, "F": 23.3, "Br": 15.2, "I": 13.4}
    assert values["Cl"] < values["O"]


def test_family_labels_read_like_the_paper():
    assert group_labels("family:group-17") == ("Halogen", "Non-halogen")
    assert group_labels("element:Fe") == ("With Fe", "Without Fe")


def test_standing_of_an_unknown_factor_is_explicit():
    scan = {"factors": [], "tested": 0, "skipped_small": []}
    assert standing(scan, "element:Xx")["rows"] == 0

import os
import re
from types import SimpleNamespace

from orr_agent.agent import Session, collect_numbers, question_kind, unverified_citations, unverified_numbers
from orr_agent.config import ROOT, load_settings
from orr_agent.dft import list_state, propose_task, record_result
from orr_agent.verify import parse_verdict, usable_text

import pytest


def test_collect_numbers_reads_nested_values_and_strings():
    assert collect_numbers({"a": [1.5, {"b": "n=57 at 0.887 V"}], "c": True}) == {1.5, 57.0, 0.887}


def test_dict_keys_count_as_tool_output():
    assert 2021.0 in collect_numbers({"groups": {"2021": 247}})


def test_citations_must_come_from_a_tool():
    known = '{"doi": "10.1016/j.x.2023.1", "passage": "the active site is stable under\\n cycling in base"}'
    assert unverified_citations("见 DOI: 10.1016/j.x.2023.1。", known) == []
    assert unverified_citations("见 10.1016/j.fake.1", known) == ["10.1016/j.fake.1"]
    assert unverified_citations('"the active site is stable under cycling in base"', known) == []
    assert len(unverified_citations('"this exact sentence was never returned by any tool"', known)) == 1
    assert unverified_citations('"the active site ... cycling in base"', known) == []


def test_text_between_two_quotes_is_not_taken_for_a_quote():
    known = '{"text": "increased sp3 carbon defects by Cl doping", "passage": "the structural defect in the carbon skeleton can disrupt it"}'
    answer = ('Doping is reported to give "sp3 carbon defects" (record A), and the literature in the library links it to '
              'defects: "the structural defect in the carbon skeleton can disrupt it".')
    assert unverified_citations(answer, known) == []


def test_chinese_punctuation_after_a_doi_is_not_part_of_it():
    known = '{"doi": "10.1002/aenm.201701345"}'
    assert unverified_citations("（DOI: 10.1002/aenm.201701345）", known) == []


def test_a_semicolon_or_colon_after_a_doi_is_not_part_of_it():
    known = '{"doi": "10.1016/j.ijhydene.2026.153518"}'
    assert unverified_citations("(DOI 10.1016/j.ijhydene.2026.153518; that passage concerns another system)", known) == []
    assert unverified_citations("DOI 10.1016/j.ijhydene.2026.153518: axial ligands", known) == []


def test_subscripts_do_not_break_a_true_quote():
    known = '{"passage": "co-adsorption of O2*/OOH* on Ru/Mn dual-atoms can increase activity"}'
    assert unverified_citations('"co-adsorption of O₂*/OOH* on Ru/Mn dual-atoms can increase activity"', known) == []


def test_scientific_notation_matches_the_tool_value():
    assert unverified_numbers("p = 6.793e-05", {6.793e-05}) == []
    assert unverified_numbers("p = 6.793e-05", collect_numbers("6.793e-05")) == []
    assert unverified_numbers("p = 7.1e-05", {6.793e-05}) == ["7.1e-05"]


def test_chinese_emphasis_quotes_are_not_treated_as_citations():
    assert unverified_citations("“数据观察”和“文献”要分开写，这是一段没有英文原文的说明", "") == []


def test_numbers_are_checked_with_rounding_and_unit_conversion():
    known = {0.887, 57.0, 0.312}
    assert unverified_numbers("中位数 0.887 V，n=57，约 887 mV，占 31.2%", known) == []
    assert unverified_numbers("中位数 0.89 V", known) == []
    assert unverified_numbers("中位数 0.912 V，n=60", known) == ["0.912", "60"]


def test_the_confidence_level_is_not_a_value_but_an_invented_95_still_is():
    assert unverified_numbers("95% CI 与 95%置信区间", set()) == []
    assert unverified_numbers("提升 95 mV", set()) == ["95"]


def test_formula_digits_and_list_numbers_are_not_treated_as_values():
    assert unverified_numbers("1. FeN4 与 H2O2，E1/2", set()) == []


def test_thousands_separators_keep_a_number_whole():
    assert unverified_numbers("17,456 records, 1,508 alkaline", {17456.0, 1508.0}) == []
    assert unverified_numbers("17,456 records", {17.0, 456.0}) == ["17,456"]
    assert collect_numbers("rows: 17,354") == {17354.0}
    assert collect_numbers([1, 2]) == {1.0, 2.0} and unverified_numbers("values 3, 456", {3.0, 456.0}) == []


def fake_client(replies):
    """A client that returns queued messages; each is a text reply or a tool call."""
    queue = list(replies)

    def create(**_):
        reply = queue.pop(0)
        calls = None
        if isinstance(reply, dict):
            function = SimpleNamespace(name=reply["name"], arguments=reply["arguments"])
            call = SimpleNamespace(id="c1", function=function)
            call.model_dump = lambda **_: {"id": "c1", "type": "function", "function": {"name": function.name, "arguments": function.arguments}}
            calls, reply = [call], None
        message = SimpleNamespace(content=reply, tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def settings(tmp_path):
    if not (ROOT / "data" / "raw").exists():
        pytest.skip("raw data not present")
    base = load_settings()
    return type(base)(**{**base.__dict__, "runs_dir": tmp_path / "runs", "dft_dir": tmp_path / "dft"})


def test_invented_numbers_are_corrected_or_disclosed(settings):
    session = Session(settings, client=fake_client(["结果是 0.912 V", "结果还是 0.912 V"]))
    reply = session.ask("概览")
    assert reply.unverified == ["0.912"]
    assert "Could not be traced to tool results" in reply.answer


def test_a_successful_correction_leaves_no_notice(settings):
    session = Session(settings, client=fake_client(["结果是 0.912 V", "无法给出该数值"]))
    reply = session.ask("概览")
    assert reply.unverified == [] and "Could not be traced" not in reply.answer


def test_every_turn_leaves_a_trace(settings):
    session = Session(settings, client=fake_client([{"name": "dataset_overview", "arguments": "{}"}, "完成"]))
    reply = session.ask("概览")
    run = settings.runs_dir / reply.run_id
    assert reply.tool_calls == ["dataset_overview"]
    assert (run / "meta.json").exists()
    assert "tool_result" in (run / "trace.jsonl").read_text(encoding="utf-8")


def test_a_bad_tool_call_is_reported_back_not_raised(settings):
    session = Session(settings, client=fake_client([{"name": "compare_factor", "arguments": '{"factor": "element:Xx"}'}, "该因素不存在"]))
    assert "不存在" in session.ask("比较").answer


@pytest.mark.parametrize("question,kind", [
    ("Which doping strategy can further improve ORR performance?", "dopant"),
    ("What dopants improve ORR activity?", "dopant"),
    ("哪种掺杂手段可以提高ORR活性？", "dopant"),
    ("有哪些掺杂策略？", "dopant"),
    ("What strategy can further improve ORR activity?", None),
    ("How does Fe on N-doped carbon perform?", None),
    ("N 掺杂碳上的 Fe 表现怎么样？", None),
])
def test_only_doping_strategy_questions_are_limited_to_dopants(question, kind):
    assert question_kind(question) == kind


def test_a_doping_question_tells_the_model_its_scope(settings):
    seen = []
    client = fake_client(["完成", "完成"])
    create = client.chat.completions.create

    def recording(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return create(**kwargs)

    client.chat.completions.create = recording
    Session(settings, client=client).ask("Which doping strategy helps?")
    Session(settings, client=client).ask("What strategy helps?")
    assert "about doping only" in seen[0] and "about doping only" not in seen[1]
    assert "whole answer in English" in seen[0]


def test_a_chinese_question_is_still_answered_in_english(settings):
    seen = []
    client = fake_client(["完成"])
    create = client.chat.completions.create

    def recording(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return create(**kwargs)

    client.chat.completions.create = recording
    Session(settings, client=client).ask("有哪些掺杂策略？")
    assert "whole answer in English" in seen[0]


def test_nothing_shown_in_the_interface_is_chinese():
    source = (ROOT / "app.py").read_text(encoding="utf-8") + (ROOT / "chainlit.md").read_text(encoding="utf-8")
    assert not re.search(r"[一-鿿]", source)


def test_focus_reaches_the_model_only_when_chosen(settings):
    seen = []
    client = fake_client(["完成", "完成"])
    create = client.chat.completions.create

    def recording(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return create(**kwargs)

    client.chat.completions.create = recording
    Session(settings, client=client, focus="element:Xx").ask("问题")
    Session(settings, client=client).ask("问题")
    assert "element:Xx" in seen[0] and "element:Xx" not in seen[1]


def test_the_model_settings_file_wins_and_empty_values_are_skipped(tmp_path):
    from orr_agent.config import load_dotenv

    (tmp_path / "llm.env").write_text("ORR_TEST_ENDPOINT=from_llm\nORR_TEST_KEY=\n", encoding="utf-8")
    (tmp_path / ".env").write_text("ORR_TEST_ENDPOINT=from_env\nORR_TEST_KEY=kept\n", encoding="utf-8")
    try:
        load_dotenv(tmp_path / "llm.env")
        load_dotenv(tmp_path / ".env")
        assert os.environ["ORR_TEST_ENDPOINT"] == "from_llm" and os.environ["ORR_TEST_KEY"] == "kept"
    finally:
        os.environ.pop("ORR_TEST_ENDPOINT", None)
        os.environ.pop("ORR_TEST_KEY", None)


def test_dft_tasks_wait_for_a_person_and_derive_the_gap(tmp_path):
    task = propose_task(tmp_path, "q", ["A", "B"], ["HOCO"], "r")
    assert task["status"] == "awaiting_human"
    entry = record_result(tmp_path, "A", -2.912, -2.010, "user", task["task_id"])
    assert entry["gap_ev"] == 0.902
    assert list_state(tmp_path)["tasks"][0]["status"] == "reported"
    with pytest.raises(ValueError):
        record_result(tmp_path, "A", -1, 0, "user", "missing")


def test_verdicts_need_a_verbatim_quote():
    text = "Fe atoms are atomically dispersed on N-doped carbon"
    good = '{"verdict": "single_atom", "quote": "atomically dispersed on N-doped carbon"}'
    invented = '{"verdict": "single_atom", "quote": "isolated single atoms"}'
    assert parse_verdict(good, text)["verdict"] == "single_atom"
    assert parse_verdict(invented, text)["verdict"] == "undetermined"
    assert parse_verdict("not json", text)["verdict"] == "undetermined"


def test_placeholders_do_not_count_as_evidence():
    assert usable_text("NA at.%; at.%") == ";"

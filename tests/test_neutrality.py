"""Guards the rule that the agent itself holds no chemical preference."""

import re
from pathlib import Path

from orr_agent import prompts, verify
from orr_agent.elements import ALL_SYMBOLS, DOPANT_FAMILIES, METAL_FAMILIES
from orr_agent.hypotheses import STRUCTURE_PATTERNS
from orr_agent.tools import Toolbox


PACKAGE = Path(prompts.__file__).parent

CHEMISTRY_WORDS = (
    "halogen", "卤", "氟", "氯", "溴", "碘", "chlor", "fluor", "brom", "iod", "硫", "磷", "硼",
    "cobalt", "iron", "nickel", "钴", "铁", "镍", "platinum", "铂",
    "电负性", "极化", "配位", "轴向", "中间体", "内禀电场", "polariz", "electronegativ",
)
DIRECTIONAL_WORDS = ("更高", "更好", "优于", "显著提升", "promising", "最优", "有前景")


def texts():
    return {
        "system": prompts.SYSTEM_PROMPT,
        "correction": prompts.CORRECTION_PROMPT,
        "focus": prompts.FOCUS_PROMPT,
        "dopant": prompts.DOPANT_PROMPT,
        "verify": verify.SYSTEM_PROMPT,
    }


def test_prompts_name_no_chemistry():
    for name, text in texts().items():
        lowered = text.lower()
        assert not [word for word in CHEMISTRY_WORDS if word in lowered], name


def test_prompts_use_no_element_symbols():
    for name, text in texts().items():
        tokens = set(re.findall(r"(?<![A-Za-z])[A-Z][a-z]?(?![A-Za-z])", text))
        assert not tokens & (ALL_SYMBOLS - {"X", "H", "O", "N"}), (name, tokens & ALL_SYMBOLS)


def test_prompts_promise_no_outcome():
    for name, text in texts().items():
        assert not [word for word in DIRECTIONAL_WORDS if word in text], name


def test_prompt_requires_checking_premises_and_scanning_first():
    assert "check the premise with the tools before answering" in prompts.SYSTEM_PROMPT
    assert "scan_factors" in prompts.SYSTEM_PROMPT


def test_prompt_asks_for_several_aspects_without_naming_them():
    assert "consider several different aspects" in prompts.SYSTEM_PROMPT


def test_prompt_keeps_scope_and_grade_and_does_not_claim_causation():
    assert "State the medium and evidence grade" in prompts.SYSTEM_PROMPT
    assert "do not present them as proven causation" in prompts.SYSTEM_PROMPT


def test_focus_narrows_the_view_without_claiming_an_outcome():
    text = prompts.FOCUS_PROMPT
    assert "does not mean the factor is effective" in text and "rank" in text
    assert "{factor}" in text


def test_tool_descriptions_name_no_chemistry():
    for schema in Toolbox.schemas():
        text = str(schema).lower()
        assert not [word for word in ("halogen", "chlor", "卤") if word in text], schema["function"]["name"]


def test_analysis_code_holds_no_preferred_factor():
    """Group names may appear in the side-by-side family table, and nowhere else."""
    for path in PACKAGE.glob("*.py"):
        if path.name == "elements.py":
            continue
        source = path.read_text(encoding="utf-8").lower()
        assert "halogen" not in source and "group-17" not in source, path.name


def test_families_are_listed_side_by_side():
    assert len(METAL_FAMILIES) >= 3 and len(DOPANT_FAMILIES) >= 4
    assert len(STRUCTURE_PATTERNS) >= 6


def test_there_is_no_code_execution_tool():
    names = {schema["function"]["name"] for schema in Toolbox.schemas()}
    assert not [name for name in names if re.search(r"python|exec|shell|eval|code", name)]

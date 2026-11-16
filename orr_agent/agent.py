"""Tool-calling loop with a full trace and a check that answers only use computed numbers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import re
import subprocess
from typing import Callable
import unicodedata
import uuid

from openai import OpenAI

from orr_agent.config import ROOT, Settings
from orr_agent.prompts import CORRECTION_PROMPT, DOPANT_PROMPT, ENGLISH_PROMPT, FOCUS_PROMPT, SYSTEM_PROMPT
from orr_agent.tools import Toolbox


# Digits grouped in thousands (17,456) are one number.
_NUMBER = re.compile(r"(?<![\w./@-])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+−]?\d+)?(?!\d)")
_CONFIDENCE_LEVEL = re.compile(r"95\s*%\s*(?=CI|置信)", re.I)
_DOI = re.compile(r"10\.\d{4,9}/[^\s)\]）】，。；、,\"”'`*]+")
# Short quotes are matched too, so that the closing mark of a short straight-quoted phrase is never
# reused as the opening mark of the text after it; only long ones are checked.
_QUOTE = re.compile(r"[“\"]([^”\"\n]+)[”\"]")
_QUOTE_MIN = 25
_DOPING_QUESTION = re.compile(
    r"(?:哪|什么|何种)[^。？?]{0,12}掺杂|掺杂[^。？?]{0,6}(?:策略|手段|方法|方式)"
    r"|\b(?:which|what)\b[^.?]{0,30}\bdop(?:ing|ants?)\b|\bdop(?:ing|ant)\s+(?:strateg|approach|method)",
    re.I,
)
_CONVERSIONS = (1.0, 1000.0, 0.001, 100.0, 0.01)
SMALL_INTEGER = 10
Event = Callable[[dict], None]


def question_kind(question: str) -> str | None:
    """A question about doping strategies is answered from dopant factors alone."""
    return "dopant" if _DOPING_QUESTION.search(question) else None


def _flat(text: str) -> str:
    unescaped = text.replace("\\n", " ").replace("\\t", " ").replace("\\", "")
    return " ".join(unicodedata.normalize("NFKC", unescaped).lower().split())


def unverified_citations(answer: str, known_text: str) -> list[str]:
    """DOIs and verbatim English quotes that no tool returned."""
    known = _flat(known_text)
    # A DOI may contain ';' or ':' inside, but at the end they belong to the sentence.
    dois = [doi.rstrip(".;:") for doi in _DOI.findall(answer)]
    missing = [doi for doi in dois if doi.lower() not in known]
    for quote in _QUOTE.findall(answer):
        if len(quote) < _QUOTE_MIN or len(re.findall(r"[A-Za-z]{2,}", quote)) < 4:
            continue
        pieces = [piece.strip(" ,.;") for piece in re.split(r"\.{3}|…", quote)]
        if not all(_flat(piece) in known for piece in pieces if piece):
            missing.append(f"“{quote[:60]}”")
    return list(dict.fromkeys(missing))


def collect_numbers(value: object) -> set[float]:
    """Every number inside a tool result, including numbers written in strings or keys."""
    found: set[float] = set()
    if isinstance(value, bool) or value is None:
        return found
    if isinstance(value, (int, float)):
        found.add(abs(float(value)))
    elif isinstance(value, str):
        found.update(abs(float(token.replace("−", "-").replace(",", ""))) for token in _NUMBER.findall(value))  # also reads 1e-05
    elif isinstance(value, dict):
        for key, item in value.items():
            found |= collect_numbers(str(key)) | collect_numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found |= collect_numbers(item)
    return found


def unverified_numbers(answer: str, known: set[float]) -> list[str]:
    """Numbers in the answer that match no tool output, allowing rounding and V/mV or %."""
    missing = []
    for token in _NUMBER.findall(_CONFIDENCE_LEVEL.sub(" ", answer)):
        mantissa, _, exponent = token.lower().replace("−", "-").replace(",", "").partition("e")
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        value = abs(float(f"{mantissa}e{exponent or 0}"))
        if decimals == 0 and not exponent and value < SMALL_INTEGER:
            continue
        tolerance = 0.5 * 10 ** (int(exponent or 0) - decimals) + 1e-12
        if not any(abs(value - source * factor) <= tolerance for source in known for factor in _CONVERSIONS):
            missing.append(token)
    return list(dict.fromkeys(missing))


def code_version() -> str:
    if os.getenv("ORR_CODE_VERSION"):
        return os.environ["ORR_CODE_VERSION"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip() or "unversioned"
    except OSError:
        return "unversioned"


@dataclass
class Reply:
    answer: str
    run_id: str
    figures: list[dict]
    tool_calls: list[str]
    unverified: list[str]
    tasks: list[str] = field(default_factory=list)


@dataclass
class Session:
    """One conversation: earlier turns stay available as plain text."""
    settings: Settings
    client: OpenAI | None = None
    focus: str | None = None
    history: list[dict] = field(default_factory=list)
    known_numbers: set[float] = field(default_factory=set)
    known_text: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.client is None:
            self.client = OpenAI(base_url=self.settings.llm_base_url, api_key=self.settings.llm_api_key, timeout=300)

    def _complete(self, messages: list[dict], tools: list[dict] | None = None):
        extra = {"tools": tools} if tools else {}
        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            max_tokens=self.settings.llm_max_tokens,
            temperature=0,
            **extra,
        )
        return response.choices[0].message

    def ask(self, question: str, on_event: Event | None = None) -> Reply:
        run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        run_dir = self.settings.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        kind = question_kind(question)
        toolbox = Toolbox(self.settings, run_dir, kind=kind)
        (run_dir / "meta.json").write_text(json.dumps({
            "question": question,
            "focus": self.focus,
            "kind": kind,
            "model": self.settings.llm_model,
            "data_version": toolbox.manifest["data_version"],
            "code_version": code_version(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        def emit(event: dict) -> None:
            with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            if on_event:
                on_event(event)

        system = SYSTEM_PROMPT + (FOCUS_PROMPT.format(factor=self.focus) if self.focus else "")
        system += DOPANT_PROMPT if kind == "dopant" else ""
        system += ENGLISH_PROMPT
        messages = [{"role": "system", "content": system}, *self.history, {"role": "user", "content": question}]
        calls: list[str] = []
        answer = ""
        for _ in range(self.settings.max_tool_rounds):
            message = self._complete(messages, Toolbox.schemas(focused=bool(self.focus)))
            if not message.tool_calls:
                answer = message.content or ""
                break
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [call.model_dump(include={"id", "type", "function"}) for call in message.tool_calls],
            })
            for call in message.tool_calls:
                calls.append(call.function.name)
                arguments = self._arguments(call.function.arguments)
                emit({"type": "tool_call", "name": call.function.name, "arguments": arguments})
                result = toolbox.call(call.function.name, arguments) if arguments is not None else {"error": "Arguments were not valid JSON"}
                content = json.dumps(result, ensure_ascii=False, default=str)
                self.known_numbers |= collect_numbers(result)
                self.known_text.append(content)
                emit({"type": "tool_result", "name": call.function.name, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        else:
            messages.append({"role": "user", "content": "The tool-call limit has been reached. Answer only from the tool results already available, and say which parts are not finished."})
            answer = self._complete(messages).content or ""

        answer, unverified = self._checked(messages, answer, question)
        emit({"type": "answer", "text": answer, "unverified": unverified})
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        return Reply(answer, run_id, toolbox.figures, calls, unverified, toolbox.tasks)

    @staticmethod
    def _arguments(raw: str) -> dict | None:
        try:
            parsed = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _checked(self, messages: list[dict], answer: str, question: str) -> tuple[str, list[str]]:
        """Ask for one correction, then disclose whatever still cannot be traced."""
        known = self.known_numbers | collect_numbers(question)
        text = "\n".join(self.known_text)

        def untraced(candidate: str) -> list[str]:
            return unverified_numbers(candidate, known) + unverified_citations(candidate, text)

        missing = untraced(answer)
        if not missing:
            return answer, []
        retry = [
            *messages,
            {"role": "assistant", "content": answer},
            {"role": "user", "content": CORRECTION_PROMPT.format(items=", ".join(missing))},
        ]
        answer = self._complete(retry).content or answer
        missing = untraced(answer)
        if missing:
            answer += f"\n\n> Could not be traced to tool results: {', '.join(missing)}"
        return answer, missing

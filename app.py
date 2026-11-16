"""Chainlit interface: a one-line progress note while working, then the answer and its figures.

Planned DFT tasks appear as cards with Approve and Reject buttons. A click here is the only way a
task is approved from the interface; the model has no tool for it.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import chainlit as cl

from orr_agent import compute, dft, structures
from orr_agent.agent import Session
from orr_agent.config import load_settings


# The focus is a viewing choice made here; the analysis package stays free of any favourite.
PROFILES = {
    "Halogen Focus": {
        "focus": "family:group-17",
        "description": "Analysis centred on halogens. Direction and conclusions come from the data.",
        "starters": (
            ("Open question", "What strategy can further improve ORR activity?"),
            ("Group comparison", "How do halogen SACs and non-halogen SACs differ in ORR performance?"),
            ("Element by element", "How do F, Cl, Br and I each perform in ORR? Is this consistent across media?"),
            ("Incorporation", "How are halogens incorporated into these catalysts, and how does that relate to performance?"),
        ),
    },
    "All Factors": {
        "focus": None,
        "description": "One uniform comparison of every candidate factor.",
        "starters": (
            ("Open question", "What strategy can further improve ORR activity?"),
            ("Doping strategies", "Which doping strategy can further improve ORR performance?"),
            ("Dataset overview", "How many records does this database hold, and what do quality control and the evidence tiers look like?"),
            ("All candidate factors", "Which factors are associated with half-wave potential in alkaline and acid media? List favourable and unfavourable directions."),
            ("DFT tasks", "Which structure templates are available for DFT, and which tasks are waiting or running?"),
        ),
    },
}

PROGRESS = {
    "focus_report": "summarising the topic",
    "dataset_overview": "reading the dataset overview",
    "list_factors": "listing candidate factors",
    "scan_factors": "testing candidate factors",
    "compare_factor": "comparing groups",
    "interpret_factor": "collecting interpretation evidence",
    "search_literature": "searching the literature",
    "element_properties": "looking up element properties",
    "query_records": "querying records",
    "audit_tiers": "checking evidence tiers",
    "list_dft_templates": "listing structure templates",
    "propose_dft_task": "building models",
    "record_dft_result": "storing a DFT result",
    "list_dft": "reading DFT tasks",
    "show_orbitals": "drawing frontier orbitals",
}


@cl.set_chat_profiles
async def profiles(current_user=None) -> list[cl.ChatProfile]:
    return [
        cl.ChatProfile(
            name=name,
            markdown_description=profile["description"],
            default=index == 0,
            starters=[cl.Starter(label=label, message=message) for label, message in profile["starters"]],
        )
        for index, (name, profile) in enumerate(PROFILES.items())
    ]


@cl.on_chat_start
async def start() -> None:
    profile = PROFILES[cl.user_session.get("chat_profile") or next(iter(PROFILES))]
    cl.user_session.set("session", Session(load_settings(), focus=profile["focus"]))


def _images(figures: list[dict]) -> list[cl.Image]:
    return [
        cl.Image(path=figure["png"], name=Path(figure["png"]).stem, display="inline", size="large", mime="image/png")
        for figure in figures
    ]


@cl.on_message
async def on_message(message: cl.Message) -> None:
    session: Session = cl.user_session.get("session")
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()

    def on_event(event: dict) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event)

    status = cl.Message(content="Analysing…")
    await status.send()
    worker = loop.run_in_executor(None, session.ask, message.content, on_event)

    while not (worker.done() and events.empty()):
        try:
            event = await asyncio.wait_for(events.get(), timeout=0.2)
        except asyncio.TimeoutError:
            continue
        if event["type"] == "tool_call":
            status.content = f"Analysing: {PROGRESS.get(event['name'], 'working')}…"
            await status.update()

    try:
        reply = await worker
    except Exception as exc:
        await status.remove()
        await cl.Message(content=f"This request did not finish: {type(exc).__name__}: {exc}").send()
        return

    await status.remove()
    footer = f"\n\n---\n*SVG files and run record: runs/{reply.run_id}*" if reply.figures else ""
    await cl.Message(content=reply.answer + footer, elements=_images(reply.figures)).send()
    batches: dict[str, int] = {}
    for task_id in reply.tasks:
        entry = await _task_card(session.settings.dft_dir, task_id)
        batches[entry["batch_id"]] = batches.get(entry["batch_id"], 0) + 1
    for batch_id, count in batches.items():
        if count > 1:
            await _batch_card(batch_id, count)


def _task_text(entry: dict) -> str:
    structure, settings = entry["structure"], entry["settings"]
    edits = ", ".join(f"{key} {value}" for key, value in entry["edits"].items()) or "unchanged"
    cell = " × ".join(f"{length:.2f}" for length in structure["cell"])
    lines = [
        f"**DFT task `{entry['task_id']}`** · {entry['label']} · {entry['calculation'].replace('_', ' ')}",
        f"Template {entry['template']} ({edits}) · {structure['atoms']} atoms · cell {cell} Å · metal–N {structure['metal_n_mean']} Å",
    ]
    if entry.get("engine") == "cp2k":
        lines.append(f"CP2K · {settings['functional']} + {settings['vdw']} · {settings['basis']} · {settings['cutoff_ry']} Ry · "
                     f"UKS, multiplicity {entry['multiplicity']} ({entry['multiplicity_source']})")
        lines.append("Writes HOCO and LUCO energies per spin and their orbital pictures.")
    else:
        lines.append(f"VASP · {settings['functional']} + {settings['vdw']} · ENCUT {settings['encut_ev']} eV · "
                     f"k-points {settings['kpoints']} · ISPIN {settings['ispin']}")
        if entry.get("incar_changes"):
            lines.append("INCAR changes: " + ", ".join(f"{key} = {value}" for key, value in entry["incar_changes"].items()))
        if entry.get("depends_on") and not entry.get("explicit_moments"):
            lines.append(f"Initial moments: taken from {entry.get('moments_source', 'the step before')}")
        elif entry.get("moments_source"):
            lines.append(f"Initial moments: {entry.get('moments_text', '')} ({entry['moments_source']})")
    if entry.get("depends_on"):
        lines.append(f"Starts from the final structure of task `{entry['depends_on']}`, after it finishes.")
    lines.append(f"Inputs: data/dft/tasks/{entry['task_id']}. Nothing runs until you approve.")
    return "\n".join(lines)


async def _batch_card(batch_id: str, count: int) -> None:
    actions = [
        cl.Action(name="approve_batch", payload={"batch_id": batch_id}, label=f"Approve all {count}"),
        cl.Action(name="reject_batch", payload={"batch_id": batch_id}, label="Reject all"),
    ]
    card = cl.Message(content=f"**Batch `{batch_id}`** · {count} tasks. Decide them one by one above, or all at once:", actions=actions)
    await card.send()
    batches = cl.user_session.get("batch_cards") or {}
    batches[batch_id] = card
    cl.user_session.set("batch_cards", batches)


async def _refresh(dft_dir: Path, batch_id: str | None) -> None:
    """Take the buttons off every card whose task no longer waits, and off a batch with nothing left to decide."""
    if not batch_id:
        return
    cards = cl.user_session.get("task_cards") or {}
    waiting = 0
    for entry in dft.batch_tasks(dft_dir, batch_id):
        if entry["status"] == "awaiting_approval":
            waiting += 1
        elif entry["task_id"] in cards:
            await cards.pop(entry["task_id"]).remove_actions()
    cl.user_session.set("task_cards", cards)
    batch = (cl.user_session.get("batch_cards") or {}).get(batch_id)
    if batch and not waiting:
        await batch.remove_actions()


def _person() -> str:
    user = cl.user_session.get("user")
    return user.identifier if user else "web interface"


def _moments_text(folder: Path) -> str:
    """Moment per element as the INCAR sets it, for the elements that start magnetic."""
    incar = structures.parse_incar((folder / "INCAR").read_text(encoding="utf-8"))
    values = [float(block.split("*")[1]) if "*" in block else float(block) for block in incar.get("MAGMOM", "").split()]
    species = [symbol for symbol, _ in compute.species_counts((folder / "POSCAR").read_text(encoding="utf-8"))]
    shown = [f"{symbol} {value:g}" for symbol, value in zip(species, values) if value]
    return ", ".join(shown) or "all 0"


async def _task_card(dft_dir: Path, task_id: str) -> dict:
    entry = dft.read_task(dft_dir, task_id)
    if entry.get("engine") != "cp2k":
        entry["moments_text"] = _moments_text(dft.task_dir(dft_dir, task_id))
    preview = dft.task_dir(dft_dir, task_id) / "preview.png"
    image = [cl.Image(path=str(preview), name=f"task_{task_id}", display="inline", size="large", mime="image/png")] if preview.exists() else []
    actions = [
        cl.Action(name="approve_task", payload={"task_id": task_id}, label="Approve and run"),
        cl.Action(name="reject_task", payload={"task_id": task_id}, label="Reject"),
    ]
    card = cl.Message(content=_task_text(entry), elements=image, actions=actions)
    await card.send()
    cards = cl.user_session.get("task_cards") or {}
    cards[task_id] = card
    cl.user_session.set("task_cards", cards)
    return entry


async def _decide(action: cl.Action, approve: bool) -> None:
    task_id = action.payload["task_id"]
    dft_dir = cl.user_session.get("session").settings.dft_dir
    try:
        entry = dft.approve_task(dft_dir, task_id, _person()) if approve else dft.reject_task(dft_dir, task_id, _person())
    except ValueError as exc:
        await cl.Message(content=f"Task `{task_id}` was not changed: {exc}").send()
        return
    card = (cl.user_session.get("task_cards") or {}).pop(task_id, None)
    await (card.remove_actions() if card else action.remove())
    await _refresh(dft_dir, entry.get("batch_id"))
    outcome = "approved. It starts when the runner finds a free GPU" if approve else "rejected. It will not run"
    follow = "" if approve else ", nor will any waiting step that builds on it"
    await cl.Message(content=f"Task `{task_id}` ({entry['label']}) {outcome}{follow}.").send()


async def _decide_batch(action: cl.Action, approve: bool) -> None:
    batch_id = action.payload["batch_id"]
    dft_dir = cl.user_session.get("session").settings.dft_dir
    # Count what was waiting: a rejection also reaches the follow-up steps.
    waiting = sum(entry["status"] == "awaiting_approval" for entry in dft.batch_tasks(dft_dir, batch_id))
    try:
        dft.decide_batch(dft_dir, batch_id, _person(), approve)
    except ValueError as exc:
        await cl.Message(content=f"Batch `{batch_id}` was not changed: {exc}").send()
        return
    await _refresh(dft_dir, batch_id)
    await action.remove()
    verb = "approved; they start as GPUs become free and earlier steps finish" if approve else "rejected; none of them will run"
    await cl.Message(content=f"Batch `{batch_id}`: {waiting} task{'s' if waiting != 1 else ''} {verb}.").send()


@cl.action_callback("approve_task")
async def approve_task(action: cl.Action) -> None:
    await _decide(action, approve=True)


@cl.action_callback("reject_task")
async def reject_task(action: cl.Action) -> None:
    await _decide(action, approve=False)


@cl.action_callback("approve_batch")
async def approve_batch(action: cl.Action) -> None:
    await _decide_batch(action, approve=True)


@cl.action_callback("reject_batch")
async def reject_batch(action: cl.Action) -> None:
    await _decide_batch(action, approve=False)

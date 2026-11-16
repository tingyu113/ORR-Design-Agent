"""Human-gated DFT tasks: the agent plans and builds models, a person approves, a runner computes.

Each modelled task is a folder `tasks/<task_id>` holding its inputs and `task.json`. Its status moves
awaiting_approval -> approved -> running -> finished or failed, or awaiting_approval -> rejected.
Only `approve_task` moves a task past awaiting_approval, and no agent tool calls it.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import uuid


TASK_ID = re.compile(r"^[0-9a-f]{8}$")
STATUSES = ("awaiting_approval", "approved", "running", "finished", "failed", "rejected")
NEXT_STATUS = {
    "awaiting_approval": {"approved", "rejected"},
    "approved": {"running", "failed"},
    "running": {"finished", "failed"},
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def propose_task(dft_dir: Path, question: str, models: list[str], properties: list[str], rationale: str) -> dict:
    """Record a proposed calculation. Nothing is executed."""
    entry = {
        "task_id": uuid.uuid4().hex[:8],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": question,
        "models": models,
        "properties": properties,
        "rationale": rationale,
    }
    _append(dft_dir / "tasks.jsonl", entry)
    return {**entry, "status": "awaiting_human"}


def record_result(dft_dir: Path, model: str, hoco_ev: float, luco_ev: float, source: str,
                  task_id: str | None = None, note: str = "") -> dict:
    """Store a calculation reported by a person, deriving the frontier gap."""
    if task_id and not any(task["task_id"] == task_id for task in _read(dft_dir / "tasks.jsonl")):
        raise ValueError(f"Unknown task_id: {task_id}")
    entry = {
        "task_id": task_id,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "hoco_ev": float(hoco_ev),
        "luco_ev": float(luco_ev),
        "gap_ev": round(float(luco_ev) - float(hoco_ev), 3),
        "source": source,
        "note": note,
    }
    _append(dft_dir / "results.jsonl", entry)
    return entry


def recorded_results(dft_dir: Path) -> list[dict]:
    """The curated frontier-orbital results, without every run the runner has computed."""
    return [result for result in _read(dft_dir / "results.jsonl") if "hoco_ev" in result]


def task_dir(dft_dir: Path, task_id: str) -> Path:
    if not TASK_ID.match(task_id or ""):
        raise ValueError(f"Not a task id: {task_id}")
    folder = dft_dir / "tasks" / task_id
    if not (folder / "task.json").exists():
        raise ValueError(f"Unknown task: {task_id}")
    return folder


def _write_task(folder: Path, entry: dict) -> None:
    """Write task.json in one step, so a reader never sees half a file."""
    temporary = folder / "task.json.tmp"
    temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, folder / "task.json")


def create_task(dft_dir: Path, spec: dict, files: dict[str, str | bytes]) -> dict:
    """A modelled task with its input files, waiting for a person."""
    task_id = uuid.uuid4().hex[:8]
    folder = dft_dir / "tasks" / task_id
    folder.mkdir(parents=True)
    for name, content in files.items():
        if isinstance(content, bytes):
            (folder / name).write_bytes(content)
        else:
            (folder / name).write_text(content, encoding="utf-8")
    # Microseconds keep tasks planned in the same second in order, so a step sorts before its follow-up.
    created = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    entry = {
        "task_id": task_id,
        "created_at": created,
        **spec,
        "status": "awaiting_approval",
        "history": [{"status": "awaiting_approval", "at": created}],
    }
    _write_task(folder, entry)
    return entry


def read_task(dft_dir: Path, task_id: str) -> dict:
    return json.loads((task_dir(dft_dir, task_id) / "task.json").read_text(encoding="utf-8"))


def update_task(dft_dir: Path, task_id: str, status: str, **fields) -> dict:
    """Move a task to its next status; any other move is refused."""
    entry = read_task(dft_dir, task_id)
    if status not in NEXT_STATUS.get(entry["status"], set()):
        raise ValueError(f"Task {task_id} is {entry['status']} and cannot become {status}")
    at = now()
    entry.update(fields)
    entry["status"] = status
    entry["history"].append({"status": status, "at": at, **({"note": fields["note"]} if "note" in fields else {})})
    _write_task(task_dir(dft_dir, task_id), entry)
    return entry


def approve_task(dft_dir: Path, task_id: str, approver: str) -> dict:
    """The only way a task becomes eligible to run. Called from the interface or the command line."""
    if not approver.strip():
        raise ValueError("An approval needs the approver's name")
    parent = read_task(dft_dir, task_id).get("depends_on")
    if parent and read_task(dft_dir, parent)["status"] in ("rejected", "failed"):
        raise ValueError(f"Task {task_id} builds on task {parent}, which will not finish")
    return update_task(dft_dir, task_id, "approved", approved_by=approver, approved_at=now())


def reject_task(dft_dir: Path, task_id: str, by: str, note: str | None = None) -> dict:
    """Reject a waiting task, and with it every waiting task that builds on it."""
    entry = update_task(dft_dir, task_id, "rejected", rejected_by=by, rejected_at=now(), **({"note": note} if note else {}))
    for child in model_tasks(dft_dir, "awaiting_approval"):
        if child.get("depends_on") == task_id:
            reject_task(dft_dir, child["task_id"], by, note=f"builds on rejected task {task_id}")
    return entry


def model_tasks(dft_dir: Path, status: str | None = None) -> list[dict]:
    entries = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (dft_dir / "tasks").glob("*/task.json")
    ]
    entries.sort(key=lambda entry: entry["created_at"])
    return [entry for entry in entries if status in (None, entry["status"])]


def batch_tasks(dft_dir: Path, batch_id: str) -> list[dict]:
    """Tasks planned together, in the order they were planned, so a parent comes before its follow-ups."""
    if not TASK_ID.match(batch_id or ""):
        raise ValueError(f"Not a batch id: {batch_id}")
    return [entry for entry in model_tasks(dft_dir) if entry.get("batch_id") == batch_id]


def decide_batch(dft_dir: Path, batch_id: str, person: str, approve: bool) -> list[dict]:
    """Approve or reject every waiting task of a batch in one step."""
    changed = []
    for entry in batch_tasks(dft_dir, batch_id):
        if read_task(dft_dir, entry["task_id"])["status"] != "awaiting_approval":
            continue
        changed.append(approve_task(dft_dir, entry["task_id"], person) if approve else reject_task(dft_dir, entry["task_id"], person))
    if not changed:
        raise ValueError(f"Batch {batch_id} has no task waiting for a decision")
    return changed


TASK_FIELDS = (
    "task_id", "batch_id", "status", "created_at", "template", "edits", "calculation", "engine", "multiplicity",
    "depends_on", "incar_changes",
    "formula", "label", "approved_by", "approved_at", "gpu", "results", "note",
)


def list_state(dft_dir: Path) -> dict:
    """All tasks with their status, plus every recorded or computed result."""
    results = _read(dft_dir / "results.jsonl")
    done = {result["task_id"] for result in results if result["task_id"]}
    tasks = [
        {**task, "status": "reported" if task["task_id"] in done else "awaiting_human"}
        for task in _read(dft_dir / "tasks.jsonl")
    ]
    computed = []
    for entry in model_tasks(dft_dir):
        tasks.append({key: entry[key] for key in TASK_FIELDS if key in entry})
        if entry["status"] == "finished":
            computed.append({"task_id": entry["task_id"], "model": entry["label"], "source": "computed by the runner", **entry["results"]})
    return {"tasks": tasks, "results": results + computed}

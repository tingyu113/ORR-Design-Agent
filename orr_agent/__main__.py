"""Command line: build the data, verify records, scan factors or ask a question."""

from __future__ import annotations

import argparse
import getpass
import json
import time

from orr_agent import compute, dft
from orr_agent.agent import Session
from orr_agent.config import load_settings
from orr_agent.data import build_records, load_records
from orr_agent.hypotheses import METRICS, SCOPES, cached_scan
from orr_agent.verify import verify_records


def main() -> None:
    parser = argparse.ArgumentParser(prog="orr_agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Rebuild data/processed from data/raw")
    verify = commands.add_parser("verify", help="Check single-atom claims against record text")
    verify.add_argument("--limit", type=int)
    scan = commands.add_parser("scan", help="Print the factor ranking")
    scan.add_argument("--metric", choices=list(METRICS), default="e12")
    scan.add_argument("--scope", choices=list(SCOPES), default="all")
    ask = commands.add_parser("ask", help="Ask the agent one question")
    ask.add_argument("question")
    ask.add_argument("--focus", help="Factor to concentrate on, e.g. element:<Symbol>")
    commands.add_parser("tasks", help="List DFT tasks and their status")
    for name, verb in (("approve", "Approve"), ("reject", "Reject")):
        decide = commands.add_parser(name, help=f"{verb} waiting DFT tasks, by id or a whole batch")
        decide.add_argument("task_ids", nargs="*")
        decide.add_argument("--batch", help="Decide every waiting task of this batch")
        decide.add_argument("--by", default=getpass.getuser(), help="Who decides")
    runner = commands.add_parser("runner", help="Submit approved DFT tasks and collect finished ones")
    runner.add_argument("--once", action="store_true", help="One pass, then exit")
    runner.add_argument("--interval", type=int, default=120, help="Seconds between passes")
    args = parser.parse_args()

    settings = load_settings()
    if args.command == "tasks":
        for entry in dft.model_tasks(settings.dft_dir):
            extra = entry.get("results", {}).get("energy_ev", entry.get("note", ""))
            after = f"after {entry['depends_on']}" if entry.get("depends_on") else ""
            print(f"{entry['task_id']}  {entry.get('batch_id', '-'):<9}{entry['status']:<18}{entry['calculation']:<13}"
                  f"{entry['label']:<24}{after:<15}{entry.get('gpu', '')!s:<5}{extra}")
    elif args.command in ("approve", "reject"):
        approve = args.command == "approve"
        if args.batch:
            changed = dft.decide_batch(settings.dft_dir, args.batch, args.by, approve)
        else:
            decide = dft.approve_task if approve else dft.reject_task
            changed = [decide(settings.dft_dir, task_id, args.by) for task_id in args.task_ids]
        for entry in changed:
            print(f"{entry['task_id']} {entry['status']} by {args.by}")
    elif args.command == "runner":
        worker = compute.Runner(settings, compute.load_compute_config())
        while True:
            for line in worker.run_once():
                print(time.strftime("%Y-%m-%d %H:%M:%S"), line, flush=True)
            if args.once:
                break
            time.sleep(args.interval)
    elif args.command == "build":
        print(json.dumps(build_records(settings), indent=2))
    elif args.command == "verify":
        records, _ = load_records(settings)
        print(json.dumps(verify_records(settings, records, args.limit), ensure_ascii=False, indent=2))
    elif args.command == "scan":
        records, manifest = load_records(settings)
        result = cached_scan(settings, records, manifest, args.metric, args.scope, False)
        for row in result["factors"]:
            print(f"{row['grade']:<12}{row['direction']:<21}{row['factor']:<34}{row['rows']:>5} rows {row['papers']:>4} papers  {row['effect']} {row['ci95']}")
    else:
        reply = Session(settings, focus=args.focus).ask(
            args.question, lambda event: print("  ->", event["name"]) if event["type"] == "tool_call" else None,
        )
        print(reply.answer)
        for figure in reply.figures:
            print("figure:", figure["png"])
        print(f"trace: runs/{reply.run_id}")


if __name__ == "__main__":
    main()

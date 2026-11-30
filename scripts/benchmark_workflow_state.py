#!/usr/bin/env python
"""Atomic checkpoint and progress state for the three-mode benchmark workflow.

The shell drivers do the work; this small helper keeps their state updates
serialized and auditable.  The state file is deliberately separate from all
prediction and evaluation outputs so it can be removed or reset without
touching scientific results.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator


SCHEMA_VERSION = 1
TERMINAL_SUCCESS = {"succeeded", "skipped"}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _empty_state(workflow: str) -> dict[str, Any]:
    now = _now()
    return {
        "schema_version": SCHEMA_VERSION,
        "workflow": workflow,
        "created_at": now,
        "updated_at": now,
        "run_id": "",
        "run_status": "idle",
        "active_plan": [],
        "tasks": {},
    }


def _parse_task_spec(spec: str) -> dict[str, str]:
    parts = spec.split("|", 3)
    if len(parts) != 4 or any(not part for part in parts):
        raise ValueError(
            "Task must use KEY|LABEL|METHOD|STAGE format; "
            f"received {spec!r}"
        )
    key, label, method, stage = parts
    return {"key": key, "label": label, "method": method, "stage": stage}


def _load_unlocked(path: Path, workflow: str = "") -> dict[str, Any]:
    if not path.exists():
        return _empty_state(workflow)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Checkpoint is not valid JSON: {path}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint must contain a JSON object: {path}")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint schema in {path}: {state.get('schema_version')!r}"
        )
    state.setdefault("tasks", {})
    state.setdefault("active_plan", [])
    state.setdefault("workflow", workflow)
    return state


def _write_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = _now()
    payload = json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


@contextmanager
def _locked_state(path: Path, workflow: str = "") -> Iterator[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{path}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        state = _load_unlocked(path, workflow)
        yield state


def _update(path: Path, workflow: str, callback: Callable[[dict[str, Any]], Any]) -> Any:
    with _locked_state(path, workflow) as state:
        result = callback(state)
        _write_atomic(path, state)
        return result


def _read(path: Path, workflow: str = "") -> dict[str, Any]:
    with _locked_state(path, workflow) as state:
        return json.loads(json.dumps(state))


def _task(state: dict[str, Any], spec: str) -> dict[str, Any]:
    if "|" in spec:
        parsed = _parse_task_spec(spec)
    else:
        key = spec
        current = state.setdefault("tasks", {}).get(key)
        if current is not None:
            current.setdefault("history", [])
            current.setdefault("attempts", 0)
            return current
        parts = key.split("::")
        if len(parts) >= 3:
            parsed = {
                "key": key,
                "label": parts[0],
                "method": parts[1],
                "stage": "::".join(parts[2:]),
            }
        else:
            parsed = {"key": key, "label": key, "method": "", "stage": ""}
    tasks = state.setdefault("tasks", {})
    current = tasks.get(parsed["key"])
    if current is None:
        current = {
            **parsed,
            "status": "pending",
            "attempts": 0,
            "history": [],
        }
        tasks[parsed["key"]] = current
    else:
        current.update({key: parsed[key] for key in ("label", "method", "stage")})
        current.setdefault("history", [])
        current.setdefault("attempts", 0)
    return current


def _history(task: dict[str, Any], event: str, **fields: Any) -> None:
    record = {"event": event, "at": _now(), **fields}
    history = task.setdefault("history", [])
    history.append(record)
    del history[:-50]


def _reset_task(task: dict[str, Any], reason: str) -> None:
    _history(task, "reset", reason=reason, previous_status=task.get("status"))
    task.update(
        {
            "status": "pending",
            "attempts": 0,
            "started_at": "",
            "finished_at": "",
            "exit_code": None,
            "message": "",
            "error": "",
        }
    )


def _recover_running(state: dict[str, Any]) -> int:
    recovered = 0
    for task in state.get("tasks", {}).values():
        if task.get("status") == "running":
            task["status"] = "failed"
            task["finished_at"] = _now()
            task["exit_code"] = 130
            task["message"] = "interrupted before checkpoint update"
            task["error"] = task["message"]
            _history(task, "interrupted", message=task["message"])
            recovered += 1
    return recovered


def _active_tasks(state: dict[str, Any]) -> list[dict[str, Any]]:
    tasks = state.get("tasks", {})
    result = []
    for key in state.get("active_plan", []):
        task = tasks.get(key)
        if task is not None:
            result.append(task)
    return result


def _progress_line(state: dict[str, Any]) -> str:
    tasks = _active_tasks(state)
    total = len(tasks)
    succeeded = sum(task.get("status") in TERMINAL_SUCCESS for task in tasks)
    running = sum(task.get("status") == "running" for task in tasks)
    failed = sum(task.get("status") == "failed" for task in tasks)
    pending = total - succeeded - running - failed
    percent = 100.0 * succeeded / total if total else 100.0
    active = [
        f"{task['label']}/{task['method']}/{task['stage']}"
        for task in tasks
        if task.get("status") == "running"
    ]
    active_text = f" active={','.join(active[:3])}" if active else ""
    if len(active) > 3:
        active_text += f"+{len(active) - 3}"
    return (
        f"[{_now()}] workflow progress: {succeeded}/{total} ({percent:.1f}%) "
        f"succeeded={succeeded} running={running} pending={pending} failed={failed}"
        f"{active_text}"
    )


def _cmd_plan(args: argparse.Namespace) -> int:
    path = Path(args.state)
    specs = [_parse_task_spec(spec) for spec in args.task]

    def mutate(state: dict[str, Any]) -> int:
        state["workflow"] = args.workflow
        recovered = _recover_running(state)
        if args.reset:
            for task in state.setdefault("tasks", {}).values():
                if task.get("key") in {item["key"] for item in specs}:
                    _reset_task(task, "RESET_CHECKPOINT=1")
        state["active_plan"] = [item["key"] for item in specs]
        state["run_id"] = args.run_id
        state["run_status"] = "running"
        for item in specs:
            task = _task(state, "|".join(item.values()))
            task.update({"label": item["label"], "method": item["method"], "stage": item["stage"]})
        return recovered

    recovered = _update(path, args.workflow, mutate)
    print(f"checkpoint plan: {len(specs)} tasks; recovered={recovered}")
    return 0


def _cmd_ensure(args: argparse.Namespace) -> int:
    path = Path(args.state)
    specs = [_parse_task_spec(spec) for spec in args.task]

    def mutate(state: dict[str, Any]) -> None:
        if args.workflow:
            state["workflow"] = args.workflow
        if args.run_id:
            state["run_id"] = args.run_id
        for item in specs:
            task = _task(state, "|".join(item.values()))
            task.update({"label": item["label"], "method": item["method"], "stage": item["stage"]})
        if not state.get("active_plan"):
            state["active_plan"] = [item["key"] for item in specs]

    _update(path, args.workflow, mutate)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    state = _read(Path(args.state))
    key = _parse_task_spec(args.task)["key"] if "|" in args.task else args.task
    task = state.get("tasks", {}).get(key)
    if task is None:
        return 1
    if task.get("status") not in TERMINAL_SUCCESS:
        return 1
    if args.signature is not None and task.get("signature") != args.signature:
        return 1
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    path = Path(args.state)

    def mutate(state: dict[str, Any]) -> None:
        task = _task(state, args.task)
        task["status"] = "running"
        task["attempts"] = int(task.get("attempts", 0)) + 1
        task["started_at"] = _now()
        task["finished_at"] = ""
        task["exit_code"] = None
        task["signature"] = args.signature or ""
        task["log"] = args.log or ""
        task["command"] = args.command or ""
        task["message"] = ""
        task["error"] = ""
        task["run_id"] = state.get("run_id", "")
        _history(task, "started", attempt=task["attempts"], signature=task["signature"])

    _update(path, args.workflow, mutate)
    return 0


def _cmd_finish(args: argparse.Namespace) -> int:
    path = Path(args.state)

    def mutate(state: dict[str, Any]) -> None:
        task = _task(state, args.task)
        status = args.status
        task["status"] = status
        task["finished_at"] = _now()
        task["exit_code"] = args.exit_code
        if args.signature is not None:
            task["signature"] = args.signature
        task["message"] = args.message or ""
        task["error"] = args.message if status == "failed" else ""
        _history(
            task,
            "finished",
            status=status,
            exit_code=args.exit_code,
            message=task["message"],
        )

    _update(path, args.workflow, mutate)
    return 0


def _cmd_invalidate(args: argparse.Namespace) -> int:
    path = Path(args.state)

    def mutate(state: dict[str, Any]) -> None:
        for key in args.task:
            task = _task(state, key)
            _history(task, "invalidated", reason=args.reason, previous_status=task.get("status"))
            task.update(
                {
                    "status": "pending",
                    "finished_at": "",
                    "exit_code": None,
                    "message": args.reason,
                    "error": "",
                }
            )

    _update(path, args.workflow, mutate)
    return 0


def _cmd_progress(args: argparse.Namespace) -> int:
    state = _read(Path(args.state))
    print(_progress_line(state), flush=True)
    if args.verbose:
        for task in _active_tasks(state):
            if task.get("status") in {"running", "failed"}:
                print(
                    f"  {task['label']}/{task['method']}/{task['stage']}: "
                    f"{task.get('status')} {task.get('message', '')}".rstrip(),
                    flush=True,
                )
    return 0


def _cmd_close(args: argparse.Namespace) -> int:
    path = Path(args.state)

    def mutate(state: dict[str, Any]) -> None:
        state["run_status"] = args.status
        state["finished_at"] = _now()
        state["exit_code"] = args.exit_code
        if args.message:
            state["message"] = args.message

    _update(path, args.workflow, mutate)
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    state = _read(Path(args.state))
    print(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan")
    plan.add_argument("--state", required=True)
    plan.add_argument("--workflow", default="benchmark-workflow")
    plan.add_argument("--run-id", required=True)
    plan.add_argument("--reset", action="store_true")
    plan.add_argument("--task", action="append", required=True)
    plan.set_defaults(function=_cmd_plan)

    ensure = subparsers.add_parser("ensure")
    ensure.add_argument("--state", required=True)
    ensure.add_argument("--workflow", default="benchmark-workflow")
    ensure.add_argument("--run-id", default="")
    ensure.add_argument("--task", action="append", required=True)
    ensure.set_defaults(function=_cmd_ensure)

    check = subparsers.add_parser("check")
    check.add_argument("--state", required=True)
    check.add_argument("--task", required=True)
    check.add_argument("--signature", default=None)
    check.set_defaults(function=_cmd_check)

    start = subparsers.add_parser("start")
    start.add_argument("--state", required=True)
    start.add_argument("--workflow", default="benchmark-workflow")
    start.add_argument("--task", required=True)
    start.add_argument("--signature", default="")
    start.add_argument("--log", default="")
    start.add_argument("--command", default="")
    start.set_defaults(function=_cmd_start)

    finish = subparsers.add_parser("finish")
    finish.add_argument("--state", required=True)
    finish.add_argument("--workflow", default="benchmark-workflow")
    finish.add_argument("--task", required=True)
    finish.add_argument("--status", choices=["succeeded", "skipped", "failed"], required=True)
    finish.add_argument("--signature", default=None)
    finish.add_argument("--exit-code", type=int, default=0)
    finish.add_argument("--message", default="")
    finish.set_defaults(function=_cmd_finish)

    invalidate = subparsers.add_parser("invalidate")
    invalidate.add_argument("--state", required=True)
    invalidate.add_argument("--workflow", default="benchmark-workflow")
    invalidate.add_argument("--reason", required=True)
    invalidate.add_argument("--task", action="append", required=True)
    invalidate.set_defaults(function=_cmd_invalidate)

    progress = subparsers.add_parser("progress")
    progress.add_argument("--state", required=True)
    progress.add_argument("--verbose", action="store_true")
    progress.set_defaults(function=_cmd_progress)

    close = subparsers.add_parser("close")
    close.add_argument("--state", required=True)
    close.add_argument("--workflow", default="benchmark-workflow")
    close.add_argument("--status", choices=["succeeded", "failed"], required=True)
    close.add_argument("--exit-code", type=int, default=0)
    close.add_argument("--message", default="")
    close.set_defaults(function=_cmd_close)

    show = subparsers.add_parser("show")
    show.add_argument("--state", required=True)
    show.set_defaults(function=_cmd_show)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return int(args.function(args))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"checkpoint error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

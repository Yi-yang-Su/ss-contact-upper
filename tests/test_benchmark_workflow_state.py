from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


HELPER = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_workflow_state.py"
TASK = "demo::msa::prediction"
TASK_SPEC = f"{TASK}|demo|msa|prediction"


def run_state(state: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HELPER), *arguments, "--state", str(state)],
        check=check,
        capture_output=True,
        text=True,
    )


def test_checkpoint_is_resumable_and_signature_bound(tmp_path: Path):
    state = tmp_path / "workflow.state.json"
    run_state(state, "plan", "--workflow", "test", "--run-id", "run-1", "--task", TASK_SPEC)
    run_state(state, "start", "--task", TASK, "--signature", "sig-1")
    run_state(
        state,
        "finish",
        "--task",
        TASK,
        "--status",
        "succeeded",
        "--signature",
        "sig-1",
    )

    assert run_state(state, "check", "--task", TASK, "--signature", "sig-1").returncode == 0
    assert run_state(state, "check", "--task", TASK, "--signature", "sig-2", check=False).returncode == 1

    payload = json.loads(state.read_text(encoding="utf-8"))
    assert payload["tasks"][TASK]["attempts"] == 1
    assert payload["tasks"][TASK]["status"] == "succeeded"


def test_running_task_is_recorded_as_interrupted_on_next_plan(tmp_path: Path):
    state = tmp_path / "workflow.state.json"
    run_state(state, "plan", "--workflow", "test", "--run-id", "run-1", "--task", TASK_SPEC)
    run_state(state, "start", "--task", TASK, "--signature", "sig-1")
    run_state(state, "plan", "--workflow", "test", "--run-id", "run-2", "--task", TASK_SPEC)

    payload = json.loads(state.read_text(encoding="utf-8"))
    task = payload["tasks"][TASK]
    assert task["status"] == "failed"
    assert task["exit_code"] == 130
    assert any(event["event"] == "interrupted" for event in task["history"])

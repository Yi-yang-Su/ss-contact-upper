from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_esmfold_predictions.py"
SPEC = importlib.util.spec_from_file_location("run_esmfold_predictions", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakeCuda:
    @staticmethod
    def empty_cache() -> None:
        return None


class FakeTorch:
    cuda = FakeCuda()


class FakeDevice:
    type = "cuda"

    def __str__(self) -> str:
        return "cuda"


@pytest.mark.parametrize("failed_target, expected_status", [(None, 0), ("bad", 1)])
def test_main_exits_nonzero_when_any_target_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_target: str | None,
    expected_status: int,
):
    fasta = tmp_path / "input.fasta"
    output = tmp_path / "output"
    fasta.write_text(">good\nAAAA\n>bad\nCCCC\n", encoding="utf-8")

    monkeypatch.setattr(
        MODULE,
        "_load_esmfold_model",
        lambda _device, _chunk: (FakeTorch(), object(), FakeDevice()),
    )

    def predict_one(**kwargs: object) -> str:
        sequence = str(kwargs["sequence"])
        if failed_target == "bad" and sequence == "CCCC":
            raise RuntimeError("simulated OOM")
        return "ATOM test\n"

    monkeypatch.setattr(MODULE, "_predict_one", predict_one)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--input-fasta",
            str(fasta),
            "--output-dir",
            str(output),
            "--device",
            "cuda",
        ],
    )

    if expected_status:
        with pytest.raises(SystemExit) as exc_info:
            MODULE.main()
        assert exc_info.value.code == expected_status
    else:
        MODULE.main()

from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "scripts" / "benchmark_workflow_lib.sh"
ENV_BIN = Path(sys.executable).parent


def run_library(
    script: str,
    *arguments: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    command_env = os.environ.copy()
    command_env.update({"ENV_BIN": str(ENV_BIN)})
    command_env.update(env or {})
    return subprocess.run(
        ["bash", "-c", f'source "{LIBRARY}"; {script}', "_", *map(str, arguments)],
        check=True,
        capture_output=True,
        text=True,
        env=command_env,
    )


def test_done_counter_uses_prediction_root_and_gpu_split_directories(tmp_path: Path):
    output = tmp_path / "predictions"
    (output / "gpu0" / "target_env").mkdir(parents=True)
    (output / "gpu1").mkdir()
    (output / "single.done.txt").touch()
    (output / "gpu0" / "split0.done.txt").touch()
    (output / "gpu1" / "split1.done.txt").touch()
    (output / "gpu0" / "target_env" / "auxiliary.done.txt").touch()

    result = run_library('workflow_count_done_files "$1"', output)

    assert result.stdout.strip() == "3"


def test_pending_fasta_matches_complete_target_ids_with_underscores(tmp_path: Path):
    input_fasta = tmp_path / "input.fasta"
    pending_fasta = tmp_path / "pending.fasta"
    output = tmp_path / "predictions"
    output.mkdir()
    input_fasta.write_text(
        ">foo\nAAAA\n>foo_bar\nBBBB\n>unfinished\nCCCC\n",
        encoding="utf-8",
    )
    (output / "foo_bar_model.done.txt").touch()

    result = run_library(
        'workflow_fasta_pending "$1" "$2" "$3"',
        input_fasta,
        pending_fasta,
        output,
    )

    assert result.stdout.strip() == "1"
    assert pending_fasta.read_text(encoding="utf-8") == ">unfinished\nCCCC\n"


def test_gpu_memory_estimate_increases_with_sequence_length(tmp_path: Path):
    short = tmp_path / "short.fasta"
    long = tmp_path / "long.fasta"
    short.write_text(">short\n" + "A" * 100 + "\n", encoding="utf-8")
    long.write_text(">long\n" + "A" * 1000 + "\n", encoding="utf-8")
    env = {
        "GPU_MEMORY_MSA_BASE_MIB": "1000",
        "GPU_MEMORY_MSA_QUADRATIC": "0.01",
        "GPU_MEMORY_SAFETY_MARGIN_MIB": "0",
    }

    short_result = run_library('workflow_gpu_memory_requirement msa "$1"', short, env=env)
    long_result = run_library('workflow_gpu_memory_requirement msa "$1"', long, env=env)

    assert short_result.stdout.strip() == "100 1100"
    assert long_result.stdout.strip() == "1000 11000"


def test_gpu_scheduler_selects_gpu_with_enough_free_memory(tmp_path: Path):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">target\n" + "A" * 100 + "\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf '0, 8000, 48000\\n1, 24000, 46000\\n'\n",
        encoding="utf-8",
    )
    nvidia_smi.chmod(0o755)

    result = run_library(
        'workflow_acquire_gpu msa "$1" test 0 1; printf "selected=%s\\n" "$WORKFLOW_GPU_DEVICE"; workflow_release_gpu',
        fasta,
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "GPU_MEMORY_MSA_BASE_MIB": "10000",
            "GPU_MEMORY_MSA_QUADRATIC": "0",
            "GPU_MEMORY_SAFETY_MARGIN_MIB": "0",
            "GPU_MEMORY_LOCK_DIR": str(tmp_path / "locks"),
        },
    )

    assert "selected=1" in result.stdout
    assert "gpu0=8000/48000MiB" not in result.stdout


def test_gpu_scheduler_rejects_impossible_requirement(tmp_path: Path):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">target\nAAAA\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf '0, 48000, 48000\\n1, 46000, 46000\\n'\n",
        encoding="utf-8",
    )
    nvidia_smi.chmod(0o755)
    command_env = os.environ.copy()
    command_env.update(
        {
            "ENV_BIN": str(ENV_BIN),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "GPU_MEMORY_ESMFOLD_BASE_MIB": "50000",
            "GPU_MEMORY_ESMFOLD_QUADRATIC": "0",
            "GPU_MEMORY_SAFETY_MARGIN_MIB": "0",
            "GPU_MEMORY_LOCK_DIR": str(tmp_path / "locks"),
        }
    )

    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{LIBRARY}"; workflow_acquire_gpu esmfold "$1" test 0 1',
            "_",
            str(fasta),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=command_env,
    )

    assert result.returncode == 2
    assert "exceeds every candidate GPU" in result.stderr


def test_gpu_scheduler_lock_prevents_reusing_busy_gpu(tmp_path: Path):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">target\nAAAA\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf '0, 30000, 48000\\n1, 20000, 46000\\n'\n",
        encoding="utf-8",
    )
    nvidia_smi.chmod(0o755)
    lock_dir = tmp_path / "locks"
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GPU_MEMORY_MSA_BASE_MIB": "10000",
        "GPU_MEMORY_MSA_QUADRATIC": "0",
        "GPU_MEMORY_SAFETY_MARGIN_MIB": "0",
        "GPU_MEMORY_LOCK_DIR": str(lock_dir),
    }
    lock_dir.mkdir()
    holder = subprocess.Popen(
        [
            "bash",
            "-c",
            f'exec 9>"{lock_dir}/gpu0.lock"; flock 9; sleep 10',
        ],
        env=os.environ.copy(),
    )
    try:
        result = run_library(
            'workflow_acquire_gpu msa "$1" test 0 1; printf "selected=%s\\n" "$WORKFLOW_GPU_DEVICE"; workflow_release_gpu',
            fasta,
            env=env,
        )
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    assert "selected=1" in result.stdout

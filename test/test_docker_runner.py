"""Check the local runner on CPU-only CI without starting Docker."""

import os
from pathlib import Path
import subprocess

import pytest


def run_script(tmp_path, **env):
    for tool, command in {"docker": 'echo "$*"', "nvidia-smi": 'printf "0\\n1\\n"'}.items():
        path = tmp_path / tool
        path.write_text(f"#!/bin/sh\n{command}\n")
        path.chmod(0o755)
    return subprocess.run(
        ["bash", str(Path(__file__).resolve().parents[1] / "test.sh"), "--build"],
        env={"PATH": f"{tmp_path}:{os.defpath}", **env},
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("ci,index", [
    ("", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("true", "https://pypi.org/simple"),
    ("1", "https://pypi.org/simple"),
])
def test_build_indexes_and_auto_gpu(tmp_path, ci, index):
    result = run_script(tmp_path, CI=ci)
    assert result.returncode == 0, result.stderr
    assert "build -f docker/Dockerfile " in result.stdout
    assert "build -f docker/Dockerfile.test " in result.stdout
    assert f"--build-arg PIP_INDEX_URL={index}" in result.stdout
    assert f"--build-arg RANK_PIP_INDEX_URL={index}" in result.stdout
    assert "--gpus device=0 " in result.stdout
    assert "RANK_TEST_DEVICE=cuda" in result.stdout


def test_select_one_visible_gpu_with_custom_index(tmp_path):
    result = run_script(tmp_path, CUDA_VISIBLE_DEVICES="1,0", RANK_PIP_INDEX_URL="https://example.org/simple")
    assert result.returncode == 0, result.stderr
    assert "--gpus device=1 " in result.stdout
    assert result.stdout.count("https://example.org/simple") == 2


@pytest.mark.parametrize("env", [{"RANK_TEST_DEVICE": "cpu"}, {"CUDA_VISIBLE_DEVICES": ""}])
def test_cpu_excludes_gpus(tmp_path, env):
    result = run_script(tmp_path, **env)
    assert result.returncode == 0, result.stderr
    assert "--gpus" not in result.stdout
    assert "RANK_TEST_DEVICE=cpu" in result.stdout


def test_explicit_cuda_rejects_hidden_devices(tmp_path):
    result = run_script(tmp_path, RANK_TEST_DEVICE="cuda", CUDA_VISIBLE_DEVICES="-1")
    assert result.returncode != 0
    assert "CUDA_VISIBLE_DEVICES" in result.stderr

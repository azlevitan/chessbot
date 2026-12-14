"""Notebook tests run without notebook packages, credentials, Internet or an accelerator."""

from contextlib import nullcontext
import hashlib
import json
import sys
import types
import zipfile

import pytest

import notebook_gpu
from run_layout import REPO_ROOT
from shards import canonical, output_name
from shard_worker import parity


@pytest.mark.parametrize("worker,expanded", [("colab", False), ("kaggle", True), ("kaggle", False)])
def test_notebook_setup_and_command(tmp_path, monkeypatch, worker, expanded):
    notebook = REPO_ROOT / "notebooks" / (worker.capitalize() + ".ipynb")
    cells = [c for c in json.loads(notebook.read_text())["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in cells)
    for cell in cells:
        compile("".join(cell["source"]), notebook.name, "exec")

    plan = {"format": "chessbot-selfplay-plan-v1", "revision": "b" * 40, "owners": [worker],
            "generation": 4, "incumbent": 2, "model_sha256": hashlib.sha256(b"test").hexdigest()}
    inputs = tmp_path / "kaggle/input/private"
    inputs.mkdir(parents=True)
    data = {"plan.json": canonical(plan), "model.onnx": b"test"}
    if expanded:
        for key, value in data.items():
            (inputs / key).write_bytes(value)
    else:
        with zipfile.ZipFile(inputs / "job.zip", "w") as z:
            for key, value in data.items():
                z.writestr(key, value)
    if worker == "colab":
        google = types.ModuleType("google.colab")
        google.files = types.SimpleNamespace(upload=lambda: {"job.zip": (inputs / "job.zip").read_bytes()})
        monkeypatch.setitem(sys.modules, "google.colab", google)
    first = "".join(cells[0]["source"]).replace('"/content/', f'"{tmp_path}/content/')
    context = {}
    exec(first.replace('"/kaggle/', f'"{tmp_path}/kaggle/'), context)
    assert context["result"].name == output_name(plan, worker)
    assert context["bundle"].exists()
    commands = []

    def launch(cmd, **kwargs):
        commands.append(cmd)
        assert kwargs["start_new_session"] and kwargs["stdout"] == notebook_gpu.subprocess.PIPE
        return nullcontext(types.SimpleNamespace(stdout=["GPU check"], wait=lambda: 0))

    monkeypatch.setattr(notebook_gpu.subprocess, "Popen", launch)
    context["repo"] = tmp_path
    exec("".join(cells[2]["source"]), context)
    assert commands == [[sys.executable, "-u", "pipeline/notebook_gpu.py", "--worker", worker,
                         "--bundle", str(context["bundle"]), "--out", str(context["out"])]]


def test_private_runtime_and_cuda_dependencies(tmp_path, monkeypatch):
    capi = tmp_path / f"ort-{notebook_gpu.ORT}/onnxruntime/capi"
    capi.mkdir(parents=True)
    lib = capi / f"libonnxruntime.so.{notebook_gpu.ORT}"
    lib.touch()
    (capi / "libonnxruntime_providers_cuda.so").touch()
    calls = []

    def install(root, names):
        if names == notebook_gpu.CUDA_LIBS:
            (root / "nvidia/cudnn/lib").mkdir(parents=True)
        calls.append(names)

    def ldd(cmd, env, **kwargs):
        assert cmd[0] == "ldd"
        return "" if "cuda-12.6" in env["LD_LIBRARY_PATH"] else "libcudnn.so.9 => not found"

    monkeypatch.setattr(notebook_gpu, "packages", install)
    monkeypatch.setattr(notebook_gpu.subprocess, "check_output", ldd)
    env = {"LD_LIBRARY_PATH": "/other"}
    notebook_gpu.setup_ort(env, tmp_path)
    assert (capi / "libonnxruntime.so.1").resolve() == (capi / "libonnxruntime.so").resolve() == lib
    assert env["ORT_LIB_PATH"] == str(capi)
    assert env["LD_LIBRARY_PATH"].endswith(":/other")
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["no_profile", "missing_batch", "failed_batch", "summary", None])
def test_worker_requires_profile_and_complete_comparison(monkeypatch, tmp_path, fault):
    rows = [{"kind": "session", "fixed_batch": 32, "cuda_verified": fault != "no_profile"}]
    rows += [{"kind": "parity", "requested_batch": i, "pass": not (i == 20 and fault == "failed_batch")}
             for i in [1, 7, 20, 31, 32, 33, 65] if not (i == 1 and fault == "missing_batch")]
    rows.append({"kind": "summary", "pass": fault != "summary"})
    output = types.SimpleNamespace(stdout="\n".join(map(json.dumps, rows)), check_returncode=lambda: None)
    monkeypatch.setattr(notebook_gpu.subprocess, "run", lambda *a, **kw: output)
    if fault:
        with pytest.raises(ValueError):
            parity("engine", tmp_path, 32)
    else:
        parity("engine", tmp_path, 32)

"""Distributed return files are untrusted. Real CPU workers exercise the production data path."""

import json
from pathlib import Path
import shutil
import zipfile

import pytest

import distribute
from config import load_config, normalize_config
from loop_lock import LoopLockError, run_lock
from run_layout import REPO_ROOT, generation_dir, read_json, read_run_json, write_run_json
import shard_worker
from shards import canonical, digest, output_name
import stages


@pytest.fixture
def setup(tmp_path):
    run = tmp_path / "run with spaces"
    model = generation_dir(run, 2) / "model.onnx"
    model.parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "engine/tests/fixtures/match_uniform.onnx", model)
    cfg = load_config(REPO_ROOT / "pipeline/configs/ci_tiny.json")
    cfg["selfplay"].update(games=7, sims=2, infer_batch=4, max_plies=8)
    cfg["seed"] = 9
    write_run_json(run, {"current_gen": 4, "best_gen": 2, "stage": "selfplay",
                         "resign_threshold": -.95, "config": cfg})
    return run, tmp_path / "job"


def make(setup, owners=("mac", "colab", "mac", "kaggle")):
    run, job = setup
    return distribute.prepare(run, job, list(owners))


def test_split_resume_import_and_loop_reuse(setup, engine_bin, monkeypatch):
    run, job = setup
    original = (run / "run.json").read_bytes()
    plan = make(setup)
    with zipfile.ZipFile(job / "job.zip") as z:
        assert sorted(z.namelist()) == ["model.onnx", "plan.json"]
        assert str(run).encode() not in z.read("plan.json")
        z.extract("model.onnx", job)  # Kaggle's expanded private input
    for w in ["mac", "colab", "kaggle"]:
        bundle = job if w == "kaggle" else job / "job.zip"
        path = shard_worker.worker(bundle, job, w, engine_bin, "cpu", limit=1)
        if w == "mac":
            assert distribute.collect(run, job) == [1, 2, 3]
            with pytest.raises(ValueError, match="missing"):
                distribute.collect(run, job, True)
        shard_worker.worker(bundle, job, w, engine_bin, "cpu")
        before = path.stat().st_mtime_ns
        shard_worker.worker(bundle, job, w, engine_bin, "cpu")
        assert path.stat().st_mtime_ns == before
    assert (run / "run.json").read_bytes() == original
    assert distribute.collect(run, job, weight=.5) == []
    target = generation_dir(run, 4)
    assert not target.exists()
    assert distribute.collect(run, job, True, weight=.5) == []
    assert (job / "run-before.json").read_bytes() == original
    state = read_run_json(run)
    expected = json.loads(original)
    expected["config"]["window"]["supervised_weight"][3] = .5
    assert state == expected
    monkeypatch.setattr(stages, "measured_run", lambda *a, **k: pytest.fail("reran imported games"))
    stages.selfplay(run, 4, state["config"], state)
    infos = [read_json(p) for p in sorted((target / "selfplay").glob("chunk_*.json"))]
    assert [v["games"] for v in infos] == [2, 2, 2, 1]
    assert [v["seed"] for v in infos] == [4000009, 4001009, 4002009, 4003009]
    assert [v["distributed_worker"] for v in infos] == plan["owners"]
    assert all(v["model"] == str(generation_dir(run, 2) / "model.onnx") for v in infos)
    with pytest.raises(ValueError, match="already exists"):
        distribute.collect(run, job, True)


def test_partial_local_fill_only_missing(setup, engine_bin):
    run, job = setup
    make(setup, ["mac", "colab"])
    shard_worker.worker(job / "job.zip", job, "mac", engine_bin)
    assert distribute.collect(run, job, apply=True, fill_local=True) == [1, 3]
    state = read_run_json(run)
    cfg = normalize_config(state["config"])
    cfg["engine"] = str(engine_bin)
    stages.selfplay(run, 4, cfg, state)
    chunks = sorted((generation_dir(run, 4) / "selfplay").glob("chunk_*.json"))
    assert [read_json(p).get("distributed_worker") for p in chunks] == ["mac", None, "mac", None]


def test_conflicts_and_locks(setup):
    run, job = setup
    with run_lock(run), pytest.raises(LoopLockError):
        make(setup)
    make(setup)
    with pytest.raises(FileExistsError):
        make(setup)
    with run_lock(run), pytest.raises(LoopLockError):
        distribute.collect(run, job)
    state = read_run_json(run)
    state["config"]["selfplay"]["sims"] += 1
    write_run_json(run, state)
    with pytest.raises(ValueError, match="changed"):
        distribute.collect(run, job)


@pytest.mark.parametrize("damage", ["wrong_job", "extra", "binary", "seed", "duplicate", "policy",
                                    "swapped", "provider", "threshold", "outcomes", "model"])
def test_no_partial_publication_on_corruption(setup, engine_bin, damage):
    run, job = setup
    plan = make(setup)
    original = (run / "run.json").read_bytes()
    shard_worker.worker(job / "job.zip", job, "mac", engine_bin)
    path = shard_worker.worker(job / "job.zip", job, "kaggle", engine_bin, "cpu")
    with zipfile.ZipFile(path) as z:
        files = {key: z.read(key) for key in z.namelist()}
    receipt = json.loads(files["receipt.json"])
    entry = receipt["chunks"][0]
    binary = "chunk_000003.bin"
    sidecar = "chunk_000003.json"
    meta = json.loads(files[sidecar])
    if damage == "extra":
        files["../escaped"] = b"never unpack"
    elif damage == "wrong_job":
        receipt["plan_sha256"] = "wrong"
    elif damage == "duplicate":
        receipt["chunks"].append(entry)
    elif damage == "swapped":
        receipt["worker"] = "colab"
    elif damage == "seed":
        meta["seed"] += 1
    elif damage == "threshold":
        meta["resign"]["threshold"] = -.7
    elif damage == "provider":
        entry["provider"] = "cuda"
    elif damage == "outcomes":
        meta["results"]["white"] += 1
    elif damage == "model":
        (generation_dir(run, 2) / "model.onnx").write_bytes(b"changed")
    elif damage == "policy":
        files[binary] = bytes(len(files[binary]))
        entry["sha256"] = digest(files[binary])
    else:
        files[binary] = files[binary][:-1]
    files[sidecar] = canonical(meta)
    entry["metadata_sha256"] = digest(files[sidecar])
    files["receipt.json"] = canonical(receipt)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    with pytest.raises(ValueError):
        distribute.collect(run, job, apply=True, fill_local=True, weight=.5)
    assert not generation_dir(run, 4).exists()
    assert original == (run / "run.json").read_bytes()
    assert not (run / "gens/escaped").exists()


def test_no_gpu_fallback(setup, engine_bin):
    _, job = setup
    plan = make(setup)
    with pytest.raises((shard_worker.subprocess.CalledProcessError, ValueError)):
        # Fixture has no convolution, even on a CUDA host.
        shard_worker.worker(job / "job.zip", job, "colab", engine_bin)
    assert not (job / output_name(plan, "colab")).exists()


def test_no_overwrite_of_short_schedules(setup):
    state = read_run_json(setup[0])
    state["config"]["window"]["supervised_weight"] = [.2]
    changed = distribute.with_weight(state, .5)
    assert changed["config"]["window"]["supervised_weight"] == [.2, .2, .2, .5, .2]


@pytest.mark.parametrize("damage", ["chunk", "model", "settings", "sidecar"])
def test_loop_checks_distributed_inputs_before_reuse(setup, engine_bin, damage):
    run, job = setup
    make(setup, ["mac"])
    shard_worker.worker(job / "job.zip", job, "mac", engine_bin)
    distribute.collect(run, job, apply=True)
    state = read_run_json(run)
    if damage == "settings":
        state["config"]["selfplay"]["sims"] += 1
    elif damage == "model":
        (generation_dir(run, 2) / "model.onnx").write_bytes(b"different")
    else:
        suffix = ".bin" if damage == "chunk" else ".json"
        path = generation_dir(run, 4) / "selfplay" / ("chunk_000000" + suffix)
        path.write_bytes(b"!" + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="changed"):
        stages.selfplay(run, 4, state["config"], state)


def test_bundle_allows_only_engine_settings(setup):
    run, job = setup
    state = read_run_json(run)
    state["config"]["selfplay"]["private_notes"] = "never send this"
    write_run_json(run, state)
    plan = make(setup)
    assert "private_notes" not in plan["selfplay"]
    with zipfile.ZipFile(job / "job.zip") as z:
        assert b"never send this" not in z.read("plan.json")


def test_portable_book_and_resume_match_local_selfplay(setup, engine_bin, tmp_path):
    run, job = setup
    book = tmp_path / "private opening path.txt"
    book.write_bytes((REPO_ROOT / "engine/data/selfplay_openings.txt").read_bytes())
    state = read_run_json(run)
    state["config"]["selfplay"].update(opening_book=str(book), opening_fraction=1)
    write_run_json(run, state)
    plan = make(setup, ["mac", "colab"])
    with zipfile.ZipFile(job / "job.zip") as bundle:
        assert str(book).encode() not in bundle.read("plan.json")
        assert bundle.read("selfplay_openings.txt") == book.read_bytes()
    assert plan["opening_book_sha256"] == digest(book.read_bytes())
    shard_worker.worker(job / "job.zip", job, "mac", engine_bin, "cpu")
    assert distribute.collect(run, job, apply=True, fill_local=True) == [1, 3]
    cfg = dict(state["config"], engine=str(engine_bin))
    stages.selfplay(run, 4, cfg, state)
    directory = generation_dir(run, 4) / "selfplay"
    for path in directory.glob("chunk_*.json"):
        row = read_json(path)
        assert row["opening_games"] == row["games"] and row["opening_fraction"] == 1
        assert row["opening_book"] == plan["opening_book_sha256"]
        assert sum(row["game_samples"]) == row["samples"]
    book.write_text("d2d4 d7d5 c2c4 e7e6\n")
    with pytest.raises(ValueError, match="book changed"):
        stages.selfplay(run, 4, cfg, state)


def test_tampered_book_is_rejected_before_worker_runs(setup, engine_bin):
    run, job = setup
    state = read_run_json(run)
    state["config"]["selfplay"].update(opening_book="engine/data/selfplay_openings.txt", opening_fraction=.2)
    write_run_json(run, state)
    make(setup, ["mac"])
    with zipfile.ZipFile(job / "job.zip") as z:
        z.extract("model.onnx", job)
    (job / "selfplay_openings.txt").write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        shard_worker.worker(job, job, "mac", engine_bin)

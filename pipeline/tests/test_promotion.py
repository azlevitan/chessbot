"""Exercise the wire format and restart logic without requiring an NVIDIA host."""
from copy import deepcopy
import json

import pytest

from config import normalize_config
import evaluate
import promotion
from promotion import A, B, replay, seal
import promotion_worker
from run_layout import REPO_ROOT, read_json, write_json_atomic
from shards import digest
from test_evaluate import report


def job_for_test():
    cfg = normalize_config({"match": {"infer_batch": 32}})
    return promotion.make_job(cfg, 6, 5, {"files": {"model.onnx": digest(b"a")}}, digest(b"b"), {})


def evidence(width=32):
    return [dict(kind="session", cuda_verified=True, requested_ep="cuda", selected_ep="cuda",
                 threads=1, fixed_batch=width)] + [
        {"kind": "parity", "requested_batch": size, "fixed_batch": width, "pass": True,
         "raw_close": True, "probabilities_close": True} for size in (1, 7, 20, 31, 32, 33, 65)
    ] + [{"kind": "summary", "batches_checked": 7, "fixed_batch": width, "pass": True}]


def winning_result(job):
    proof = {k: dict(sha256=v, rows=evidence(job["opts"]["infer_batch"])) for k, v in job["models"].items()}
    reports = []
    result = seal(job, proof, reports)
    while True:
        decision, pending = replay(job, result, partial=True)
        if pending is None:
            return result
        opponent, index, games = pending
        opts = job["opts"]
        block = report({"--a": A, "--b": opponent, "--seed": opts["seed_base"],
                        "--opening-offset": index * opts["block_games"] // 2,
                        "--games": games, "--max-plies": opts["max_plies"],
                        "--batch": opts["batch"], "--sims": opts["sims"]}, all_wins=True)
        reports.append(dict(seconds=10.5, started_unix=1000, report=block))
        result = seal(job, proof, reports)


@pytest.mark.parametrize("fault", [
    "revision", "config_sha256", "selection_sha256", "book_sha256", "openings", "models", "opts",
])
def test_return_must_match_entire_local_job(fault):
    plan = job_for_test()
    result = winning_result(plan)
    stale = dict(plan, **{fault: "changed"})
    with pytest.raises(ValueError, match="stale"):
        replay(plan, seal(stale, result["verified"], result["reports"]))


def test_recompute_every_block_and_stop_before_anchors():
    job = job_for_test()
    result = winning_result(job)
    decision, pending = replay(job, result)
    assert decision["reason"] == "sprt_accept" and decision["games"] == 80 and pending is None
    blocks = result["reports"]
    assert [b["report"]["b"] for b in blocks] == [B, B, "random", "material"]
    # Reseal even invalid data: a valid envelope alone never establishes eligibility.
    for invalid in ([], blocks[:-1], blocks[:1], blocks[1:], blocks+[blocks[0]],
                    blocks[:2]+[blocks[1]]+blocks[2:], blocks[:2]+blocks[:2], blocks[::-1],
                    blocks[:2]+blocks[2:][::-1], blocks[:2]+[blocks[2]]*2):
        with pytest.raises(ValueError):
            replay(job, seal(job, result["verified"], invalid))
    for index in range(len(blocks)):
        for field in ("white", "opening", "result"):
            altered = deepcopy(blocks)
            altered[index]["report"]["results"][0][field] = "invalid"
            with pytest.raises(ValueError):
                replay(job, seal(job, result["verified"], altered))
    blocks[-1]["seconds"] = -1
    with pytest.raises(ValueError, match="timing"):
        replay(job, seal(job, result["verified"], blocks))


@pytest.mark.parametrize("player", [A, B])
def test_both_cuda_profiles_and_all_probe_sizes_required(player):
    plan = job_for_test()
    result = winning_result(plan)
    for field, value in [("cuda_verified", False), ("selected_ep", "cpu"), ("fixed_batch", 1)]:
        altered = deepcopy(result["verified"])
        altered[player]["rows"][0][field] = value
        with pytest.raises(ValueError):
            replay(plan, seal(plan, altered, result["reports"]))
    result["verified"][player]["rows"].pop(4)
    with pytest.raises(ValueError):
        replay(plan, seal(plan, result["verified"], result["reports"]))


def test_worker_interruption_and_rejection_need_no_anchors(tmp_path, monkeypatch, engine_bin):
    # Use the real Rust match command with a CPU fixture. Only substitute
    # the unavailable CUDA provider and profiling evidence in this test.
    bundle, out = tmp_path/"job", tmp_path/"out"
    bundle.mkdir()
    model = (REPO_ROOT / "engine/tests/fixtures/match_uniform.onnx").read_bytes()
    job = job_for_test()
    job["models"] = {A: digest(model), B: digest(model)}
    job["opts"].update(max_games=10, block_games=6, max_plies=8, sims=2)
    job["openings"] = job["openings"][:10]  # anchors still have 20 games
    write_json_atomic(bundle/"promotion.json", job)
    for name in (A, B):
        (bundle/name).write_bytes(model)
    calls, profiles = [], []
    actual = evaluate.measured_run

    def cpu(command, **kwargs):
        assert command[command.index("--ep")+1] == "cuda"
        command[command.index("--ep")+1] = "cpu"
        calls.append(command[command.index("--opening-offset")+1])
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return actual(command, **kwargs)

    def profile(engine, path, width, threads):
        profiles.append((path/"model.onnx").resolve().name)
        return evidence(width)

    monkeypatch.setattr(evaluate, "measured_run", cpu)
    monkeypatch.setattr(promotion_worker, "parity", profile)
    with pytest.raises(KeyboardInterrupt):
        promotion_worker.worker(bundle, out, engine_bin)
    path = out/"promotion-result.json"
    first = read_json(path)
    with pytest.raises(ValueError, match="incomplete"):
        replay(job, first)
    (bundle/B).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        promotion_worker.worker(bundle, out, engine_bin)
    (bundle/B).write_bytes(model)
    assert promotion_worker.worker(bundle, out, engine_bin) == path
    result = read_json(path)
    assert result["reports"][:1] == first["reports"]
    decision, _ = replay(job, result)
    assert not decision["promoted"] and decision["games"] == 10
    assert [x["report"]["games"] for x in result["reports"]] == [6, 4]
    assert promotion_worker.worker(bundle, out, engine_bin) == path
    assert calls == ["0", "3", "3"] and profiles == [A, B, A, B]
    with pytest.raises(ValueError, match="extra"):
        replay(job, seal(job, result["verified"], result["reports"] + [result["reports"][0]]))


def test_kaggle_promotion_input_and_restart(tmp_path):
    notebook = json.loads((REPO_ROOT/"notebooks/Kaggle.ipynb").read_text())
    first = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    inputs, out = tmp_path/"kaggle/input", tmp_path/"kaggle/working"
    out.mkdir(parents=True)
    write_json_atomic(inputs/"bundle/promotion.json", job_for_test())
    write_json_atomic(inputs/"backup/promotion-result.json", {"saved": 1})
    context = {}
    code = "".join(first["source"]).replace('"/kaggle/', f'"{tmp_path}/kaggle/')
    exec(code, context)
    assert context["bundle"] == inputs/"bundle" and context["worker"] == "promotion"
    result = context["result"]
    assert result == out/"promotion-result.json" and read_json(result) == {"saved": 1}
    write_json_atomic(result, {"saved": 2})
    exec(code, context)
    assert read_json(result) == {"saved": 2}

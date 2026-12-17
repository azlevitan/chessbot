"""Tiny, independent budget runs from D, selection and cached promotion recovery."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

import candidates
from config import load_config
import distribute
import elite
import experiment
import gen6
import loop
import promote
from run_layout import REPO_ROOT, generation_dir, read_json, read_run_json, write_json_atomic, write_run_json
import shard_worker
import stages
from test_elite import archive, game, settings
from test_promotion import winning_result


def profile():
    cfg = load_config(REPO_ROOT/"pipeline/configs/m1_overnight.json")
    cfg["selfplay"]["sims"] = 400
    return cfg


def published_d(run, pool, source):
    g5 = generation_dir(run, 5)
    work = run.parent/"old"
    candidate = work/"D"
    candidate.mkdir(parents=True)
    for f in candidates.FILES:
        shutil.copyfile(source/f, candidate/f)
    write_json_atomic(candidate/"train.json", dict(candidate="D", blocks=6, q_ratio=.1, steps=4000))
    old = dict(run=str(run), generation=5, incumbent=4, trials={"D": [6, .1]}, config=profile(),
               pool_hash=elite.sha(pool/"manifest.json"), format="chessbot-comparison-v1")
    write_json_atomic(work/"plan.json", old)
    receipt = candidates.receipt(candidate, old, "D")
    write_json_atomic(candidate/"receipt.json", receipt)
    shutil.copytree(candidate, g5)
    write_json_atomic(g5/"selection.json", dict(work=str(work), **receipt))
    write_json_atomic(g5/"decision.json", dict(promoted=True, reason="sprt_accept", games=80, score=.73125,
                                              pair_counts=[1, 2, 11, 11, 15], llr=3.812,
                                              elo=173.887, elo_ci95=[103,248]))
    for opponent in ("random", "material"):
        write_json_atomic(g5/f"anchors/vs_{opponent}.json", dict(games=20, a_score=1.))
    (run/"ladder.json").write_text(json.dumps([dict(gen=4, elo=74.84),
                                               dict(gen=5, elo=248.727, vs_random=1., vs_material=1.)]))
    (run/"report.tsv").write_text("gen\tpromoted\tladder_elo\treason\tscore\tvs_random\tvs_material\n"
                                  "5\tTrue\t248.727\tsprt_accept\t0.73125\t1.0\t1.0\n")
    write_run_json(run, dict(current_gen=6, best_gen=5, stage="selfplay", config=profile(),
                             resign_threshold=-.95))


def test_production_budgets_and_frozen_fields():
    shared = dict(seed=5, config=profile(), checkpoint="a", revision="a"*40, recipe="gen6",
                  format=gen6.FORMAT, holdout="holdout", replay_hashes=["a"], extra_hashes=["b"])
    plan = dict(shared, trials=gen6.recipes(shared))
    assert [t["steps"] for t in plan["trials"].values()] == [4000, 8000, 12000]
    for trial in plan["trials"].values():
        assert (trial["blocks"], trial["channels"], trial["q_ratio"], trial["seed"]) == (6,64,.1,5)
        assert (trial["batch_size"], trial["warmup_steps"], trial["lr_floor"]) == (512, 100, .0001)
        assert trial["human"] == "original+extra" and trial["weights"] == [.5, .5]
    for field in shared:
        with pytest.raises(ValueError, match="changed"):
            experiment.verify_plan(plan, dict(plan, **{field: "modified"}))
    for field in plan["trials"]["A"]:
        changed = deepcopy(plan)
        changed["trials"]["A"][field] = "modified"
        with pytest.raises(ValueError, match="changed"):
            experiment.verify_plan(changed, plan)


def test_production_window(tmp_path):
    replay = []
    for g in range(3, 7):
        for i in range(24):
            file = generation_dir(tmp_path, g) / "selfplay" / f"chunk_{i:06d}.bin"
            write_json_atomic(file.with_suffix(".json"), dict(games=50))
            file.touch()
            replay.append(str(file))
    plan = dict(run=str(tmp_path), holdout=replay.pop(), replay=replay, original_count=4194402)
    meta = dict(added=11805673, test_games=1000)
    gen6.check_data(plan, meta)
    with pytest.raises(ValueError, match="Elite"):
        gen6.check_data(plan, dict(meta, test_games=0))
    with pytest.raises(ValueError, match="window"):
        gen6.check_data(dict(plan, replay=replay[1:]), meta)


def test_from_d_to_remote_cache(settings, ci_tiny_bootstrap, monkeypatch):
    a = settings
    run, pool = a.run, a.out
    archive(a.zips/"trial.zip", game("1. e4 c5") + game("1. e4 c6 2. d4 d5"))
    a.apply = True
    elite.build(a)
    published_d(run, pool, generation_dir(ci_tiny_bootstrap, 0))
    state = read_run_json(run)
    gen6.champion(run, state)
    with pytest.raises(ValueError, match="Gen 5"):
        gen6.champion(run, dict(state, best_gen=4))
    state["config"]["train"]["lr"] = .002
    with pytest.raises(ValueError, match="optimizer"):
        gen6.champion(run, state)
    # Reduce the workload only. Retain real receipts, Rust records, train,
    # export, replay, selection and the locked loop's normal state changes.
    cfg = load_config(REPO_ROOT/"pipeline/configs/ci_tiny.json")
    cfg["selfplay"].update(games=4, games_per_chunk=2, sims=2, max_plies=12)
    cfg["match"].update(sims=2, max_games=8, infer_batch=4)
    cfg["train"].update(batch_size=4, warmup_steps=1, val_samples=8)
    write_run_json(run, dict(state, config=cfg))
    monkeypatch.setattr(gen6, "check_settings", lambda *_: None)
    monkeypatch.setattr(gen6, "check_data", lambda *_: None)
    monkeypatch.setattr(gen6, "BUDGETS", {"A": 2, "B": 4, "C": 6})
    job, work, remote = (run.parent/n for n in ("job", "trials", "promotion"))
    distribute.prepare(run, job, ["mac"], gen6=True)
    shard_worker.worker(job/"job.zip", job, "mac", a.engine)
    for kwargs in ({}, dict(weight=.5, fill_local=True)):
        with pytest.raises(ValueError, match="weight"):
            distribute.collect(run, job, apply=True, **kwargs)
    assert distribute.collect(run, job, apply=True, weight=.5) == []
    before = read_run_json(run)
    with pytest.raises(ValueError, match="finish Gen 6"):
        loop.guard_loop(run, before)
    target = generation_dir(run, 6)

    def invoke(action, *args):
        return experiment.main([action, "--run", str(run), "--work", str(work), *map(str,args)])

    assert invoke("plan", "--pool", pool) == 1
    assert invoke("plan", "--recipe", "gen6") == 1
    assert invoke("plan", "--pool", pool, "--recipe", "gen6") == 0
    plan = read_json(work/"plan.json")
    assert plan["seed"] == 5 and plan["holdout"] not in plan["replay"]
    pending = work/"B.pending"
    candidates.train_pending(work, pending, plan, "B")
    recorded = read_json(pending/"trained.json")
    assert recorded["recipe"] == plan["trials"]["B"]
    with pytest.raises(ValueError, match="pending checkpoint changed"):
        candidates.train_one(work, dict(plan, revision="b"*40), "B")
    assert invoke("train") == 0
    assert not pending.exists()
    assert candidates.checked(work, plan, "B")["files"]["model.pt"] == recorded["files"]["model.pt"]
    for name, steps in gen6.BUDGETS.items():
        row = read_json(work/name/"train.json")
        assert row["sources"][1]["samples"] == 8 and row["steps"] == steps
        assert row["recipe"] == plan["trials"][name] == candidates.checked(work, plan, name)["recipe"]
        assert row["baseline_selfplay_val"] == read_json(work/"A/train.json")["baseline_selfplay_val"]
        assert row["peak_rss_bytes"] > 0 and row["seconds"] > 0
        assert sum(d["draws"] for d in row["draw_counts"]) == steps * 4
        history = [json.loads(s) for s in (work/name/"train_history.jsonl").read_text().splitlines()]
        assert history[0]["metadata"]["init_checkpoint"] == str(generation_dir(run, 5)/"model.pt")
        assert history[-2]["lr"] == pytest.approx(.0001)
    summary = work/"C/train.json"
    original = summary.read_bytes()
    row = read_json(summary)
    row["draw_hashes"]["8"] = "f" * 64
    write_json_atomic(summary, row)
    write_json_atomic(work/"C/receipt.json", candidates.receipt(work/"C", plan, "C"))
    assert invoke("select", "--candidate", "C", "--apply") == 1
    assert not (target/"selection.json").exists()
    summary.write_bytes(original)
    write_json_atomic(work/"C/receipt.json", candidates.receipt(work/"C", plan, "C"))
    assert invoke("screen", "--games", 4) == 0
    assert {p.name for p in work.glob("*-4.json")} == {"BA-4.json", "CA-4.json"}
    assert invoke("select", "--candidate", "C", "--apply") == 0
    selection = read_json(target/"selection.json")
    assert selection["recipe"]["steps"] == 6
    sidecar = Path(plan["holdout"]).with_suffix(".json")
    original = sidecar.read_bytes()
    sidecar.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="chunk changed"):
        candidates.install_selection(run, target, before)
    sidecar.write_bytes(original)
    assert not (target/"model.pt").exists()
    prepared = promote.prepare(run, remote)
    assert str(run) not in json.dumps(prepared)
    assert sorted(p.name for p in remote.iterdir()) == ["challenger.onnx", "incumbent.onnx", "promotion.json"]
    path = run.parent/"result.json"
    result = winning_result(prepared)
    write_json_atomic(path, result)
    decision = promote.collect(run, remote, path)
    assert decision["promoted"] and not (target/"match").exists()
    assert not (target/"remote.json").exists()
    rename = Path.rename

    def interrupt(src, dest):
        if dest == target/"match":
            raise KeyboardInterrupt()
        return rename(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(KeyboardInterrupt):
            promote.collect(run, remote, path, apply=True)
    with pytest.raises(ValueError, match="incomplete"):
        loop.guard_loop(run, before)
    assert promote.collect(run, remote, path, apply=True) == decision
    block = target/"match/block_00.json"
    stamp = block.stat().st_mtime_ns
    assert promote.collect(run, remote, path, apply=True) == decision
    assert block.stat().st_mtime_ns == stamp and not (target/"decision.json").exists()
    assert read_run_json(run) == before
    saved = block.read_bytes()
    block.write_text("{}")
    with pytest.raises(ValueError, match="conflicting"):
        promote.collect(run, remote, path, apply=True)
    assert block.read_text() == "{}"
    block.write_bytes(saved)

    def stage(run, engine, state):
        proposed = deepcopy(state)
        getattr(stages, state["stage"])(run, 6, dict(cfg, engine=str(engine)), proposed)
        return proposed

    monkeypatch.setattr(loop, "run_stage", stage)
    loop.run_loop(loop.parse_args(["--run", str(run), "--engine", "no-local-engine", "--until-gen", "6"]))
    assert read_json(target/"decision.json") == decision
    assert read_json(target/"train.json")["steps"] == 6
    assert read_run_json(run) == dict(before, current_gen=7, best_gen=6)

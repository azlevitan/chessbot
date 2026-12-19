"""Matched trial accounting and confirmation use separate frozen artifacts."""
from copy import deepcopy
import csv
import json
import shutil
import subprocess

import pytest

import candidates
from comparison_plan import configure, validate_training
from config import normalize_config
import experiment
import gen6
import replication
from run_layout import REPO_ROOT, generation_dir, read_json, write_json_atomic
import scorecard
from trial_matches import confirm, BOOK_HASH


def base(tmp_path):
    cfg = normalize_config({"seed": 1, "train": {"batch_size": 2, "steps_per_epoch": 1},
                            "match": {"sims": 2, "batch": 1, "max_plies": 12}})
    recipes = read_json(REPO_ROOT / "docs/phase9_recipes.json")
    return dict(run=str(tmp_path / "run"), revision="abc", checkpoint="checkpoint", generation=7, incumbent=6,
                holdout="held.bin", seed=7, config=cfg, trials={n: [6, .1] for n in recipes},
                recipes={k: dict(v, steps=2) for k, v in recipes.items()})


def test_seeds_only_change_training_and_freeze_on_resume(tmp_path):
    plan = base(tmp_path)
    original = deepcopy(plan)
    root = tmp_path / "rep"
    seeds = [0, 2**64-1]
    first = replication.prepare(root, plan, seeds, validation_steps=5, compute_seconds=10)
    assert plan == original
    assert list(first.items()) == list(replication.expand([root]))
    assert first == replication.prepare(root, plan, seeds, validation_steps=5, compute_seconds=10)
    assert len(set(map(scorecard.design, first.values()))) == 1
    for seed, frozen in zip(seeds, first.values()):
        assert frozen["seed"] == seed and frozen["config"] == plan["config"]
        assert frozen["experiment"] == dict(training_seed=seed, validation_steps=5, compute_seconds=10)
    with pytest.raises(ValueError, match="changed"):
        replication.prepare(root, plan, seeds, validation_steps=4, compute_seconds=10)
    with pytest.raises(ValueError, match="distinct"):
        replication.prepare(root, plan, [7, 7])
    for bad in [dict(training_seed=-1), dict(training_seed=2**64), dict(training_seed=False),
                dict(compute_seconds=float("nan")), dict(compute_seconds=0), dict(validation_steps=0)]:
        with pytest.raises(ValueError):
            configure(plan, **bad)
    legacy = dict(plan, format=gen6.FORMAT)
    del legacy["recipes"]
    assert configure(legacy) is legacy
    with pytest.raises(ValueError, match="fixed"):
        configure(legacy, training_seed=8)
    write_json_atomic(root / "seed-0/plan.json", plan)
    with pytest.raises(ValueError, match="plan changed"):
        list(replication.expand([root]))


def test_validate_training_requires_real_time_and_draws(tmp_path):
    plan = configure(base(tmp_path), compute_seconds=10)
    row = dict(steps=2, step_limit=5, compute_seconds=10, elapsed_seconds=10.2,
               stop_reason="time", setup_seconds=1, samples_seen=4, draw_counts=[{"draws": 4}],
               intermediate_selfplay=True, val={"samples": 1}, selfplay_val={"samples": 1})
    cfg = {"steps": 5, "batch_size": 2}
    validate_training(plan, cfg, row)
    for bad in [dict(samples_seen=10), dict(draw_counts=[{"draws": 10}]), dict(elapsed_seconds=9),
                dict(stop_reason="steps"), dict(compute_seconds=9), dict(selfplay_val=None)]:
        with pytest.raises(ValueError):
            validate_training(plan, cfg, dict(row, **bad))


def write_trial(work, plan, name, gain):
    folder = work / name
    folder.mkdir()
    for f in ("model.pt", "model.onnx"):
        (folder / f).write_text(name)
    meta = dict(device="cpu", seed=plan["seed"], steps=2, steps_per_epoch=1)
    events = [dict(event="start", metadata=meta)]
    for i in range(3):
        metric = dict(wdl_brier=0.5 - gain * i/2, wdl_loss=.8, wdl_accuracy=.6,
                      policy_kl=.5, policy_top1=.1, policy_loss=.8, samples=10)
        events.append(dict(event="metrics", steps=i, seconds=i+1, elapsed_seconds=i+3,
                           val=metric, selfplay_val=metric, samples_seen=2*i, lr=.1))
    events.append(dict(event="complete", steps=2))
    with (folder / "train_history.jsonl").open("w") as stream:
        print(json.dumps(dict(attempt_id="failed", event="metrics", steps=999)), file=stream)
        for e in events:
            print(json.dumps(dict(e, attempt_id="ok")), file=stream)
    row = dict(meta, candidate=name, attempt_id="ok", recipe=plan["recipes"][name], seconds=3,
               setup_seconds=2, elapsed_seconds=5, priority_summary={"seconds": 1}, samples_seen=4,
               baseline_val=events[1]["val"], baseline_selfplay_val=events[1]["val"],
               val=metric, selfplay_val=metric, intermediate_selfplay=True, blocks=6, q_ratio=.1,
               sources=[{"samples": 10}]*2, draw_counts=[dict(draws=2, distinct=1)]*2,
               value_drift=dict(alarm=False, tolerance=.01), peak_rss_bytes=512)
    write_json_atomic(folder / "train.json", row)
    write_json_atomic(folder / "receipt.json", candidates.receipt(folder, plan, name))


def test_scorecard_is_paired_validates_recipes_and_omits_failed_attempts(tmp_path):
    root = tmp_path / "rep"
    plans = replication.prepare(root, base(tmp_path), [8, 9])
    for work, plan in plans.items():
        for name, gain in zip("AEHI", [.01, .03, .04, .10]):
            write_trial(work, plan, name, gain + .01 * (plan["seed"] - 8))
    out = tmp_path / "report"
    assert experiment.main(["scorecard", "--work", str(root), "--out", str(out),
                            "--factorial", *"AEHI"]) == 0
    report = read_json(out / "scorecard.json")
    assert len(report["curves"]) == 24 and len(report["paired_deltas"]) == 6
    assert report["trials"][0]["human_brier_gain_per_hour"] == pytest.approx(7.2)
    assert report["trials"][0]["selfplay_coverage"] == .1
    assert report["paired_deltas"][0]["selfplay_brier_gain"] == pytest.approx(.02)
    means = {r["label"]: r["mean"] for r in report["effect_summary"] if r["metric"] == "selfplay_brier_gain"}
    assert means == pytest.approx(dict(interaction=.04, priority=.05, **{"lambda": .04}))
    assert "Factorial effects" in (out / "index.html").read_text()
    with (out / "trials.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 8
    with pytest.raises(ValueError, match="duplicate"):
        scorecard.analyze([root, root / "seed-8"])
    other = tmp_path / "other"
    replication.publish(other, configure(base(tmp_path), training_seed=10, validation_steps=2))
    with pytest.raises(ValueError, match="unmatched"):
        scorecard.analyze([root, other])
    recipes = deepcopy(plan["recipes"])
    recipes["I"]["q_ratio"] = .3
    with pytest.raises(ValueError, match="differ only"):
        scorecard.validate_factorial(recipes, list("AEHI"), "A")
    (root / "seed-8/A/train.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        scorecard.analyze([root])


def test_fixed_confirmation_reuses_validated_blocks(tmp_path, ci_tiny_bootstrap, engine_bin, monkeypatch):
    work = tmp_path / "trials"
    plan = configure(base(tmp_path))
    replication.publish(work, plan)
    for name in ("A", "H"):
        folder = work / name
        folder.mkdir()
        for f in candidates.FILES:
            shutil.copyfile(generation_dir(ci_tiny_bootstrap, 0) / f, folder / f)
        write_json_atomic(folder / "receipt.json", candidates.receipt(folder, plan, name))

    def play(games=6, block=4, offset=2):
        return confirm(engine_bin, work, plan, "H", "A", games, block, offset)

    result = play()
    assert result["pairs"] == 3 and result["book_sha256"] == BOOK_HASH
    assert result["wins"] + result["draws"] + result["losses"] == 6
    assert sum(result["pair_counts"]) == 3 and result["score_ci95"][0] <= result["score"] <= result["score_ci95"][1]
    folder = work / "confirmation/H.A"
    assert {p.name for p in folder.glob("block-*.json")} == {"block-002.json", "block-004.json"}
    assert not (work / "race.json").exists() and not (tmp_path / "run").exists()
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected match"))
    assert play() == result == confirm(None, work, plan, "H", "A", 6, 4, 2)
    for args in [(5,), (400,), (6, 3), (8,), (6, 2), (6, 4, 1)]:
        with pytest.raises(ValueError):
            play(*args)
    path = folder / "block-002.json"
    bad = read_json(path)
    bad["match"]["seed"] += 1
    write_json_atomic(path, bad)
    with pytest.raises(ValueError, match="changed"):
        play()


def test_confirmation_summary_does_not_pool_games_or_mismatched_schedules(tmp_path, monkeypatch):
    plans = replication.prepare(tmp_path / "arms", base(tmp_path), [8, 9])
    for work, plan in plans.items():
        for name in "AH":
            write_trial(work, plan, name, .01)

    def results(work, plan, control, rows, warnings):
        rows["H"].update(confirmation_games=400, confirmation_opening_offset=0,
                         confirmation_engine_sha256=engines[plan["seed"]],
                         confirmation_score=.45 if plan["seed"] == 8 else .55,
                         confirmation_elo=-35 if plan["seed"] == 8 else 35)

    monkeypatch.setattr(scorecard, "matches", results)
    engines = {8: "first", 9: "second"}
    report = scorecard.analyze([tmp_path / "arms"], names=["A", "H"])
    assert not report["confirmation_summary"] and "No mean" in report["warnings"][0]
    engines[9] = "first"
    report = scorecard.analyze([tmp_path / "arms"], names=["A", "H"])
    score, elo = report["confirmation_summary"]
    assert score["n"] == 2 and score["mean"] == .5 and elo["mean"] == 0
    assert "positive" not in score

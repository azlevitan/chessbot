"""Successive-elimination racing of trial candidates against a control."""
import pytest

import racing


def scripted(strengths, calls=None):
    """Deterministic blocks: each candidate always scores its fixed pair score."""
    def play(name, offset, pairs):
        if calls is not None:
            calls.append((name, offset, pairs))
        return [strengths[name]] * pairs
    return play


def test_clear_winner_eliminates_the_rest_early():
    calls = []
    report = racing.race(scripted({"B": 4, "C": 2, "D": 1}, calls), ["B", "C", "D"],
                         block_pairs=5, max_pairs=50, book_pairs=100)
    assert report["winner"] == "B" and report["decided"]
    assert report["pairs"] < 50
    # Every surviving candidate played the same openings each round.
    first_round = [call for call in calls if call[1] == 0]
    assert first_round == [("B", 0, 5), ("C", 0, 5), ("D", 0, 5)]


def test_unclear_race_prefers_earliest_listed_survivor():
    # Two equal challengers that cannot be separated from the control or each other.
    play = lambda name, offset, pairs: [1, 3] * (pairs // 2)
    report = racing.race(play, ["Short", "Long"], block_pairs=4, max_pairs=8, book_pairs=100)
    assert not report["decided"] and report["pairs"] == 8
    assert report["winner"] == racing.CONTROL  # control listed first: keep the incumbent recipe
    report = racing.race(play, ["Short", "Long"], block_pairs=4, max_pairs=8, book_pairs=100,
                         control_first=False)
    assert report["winner"] == "Short"


def test_control_wins_when_every_challenger_is_worse():
    report = racing.race(scripted({"B": 0, "C": 0}), ["B", "C"], block_pairs=6,
                         max_pairs=60, book_pairs=100)
    assert report["winner"] == racing.CONTROL and report["survivors"] == [racing.CONTROL]


def test_budget_is_capped_by_the_book_and_validated():
    play = lambda name, offset, pairs: [2] * pairs
    report = racing.race(play, ["B"], block_pairs=10, max_pairs=500, book_pairs=30)
    assert report["max_pairs"] == 30 and report["pairs"] == 30
    for kwargs in (dict(block_pairs=0, max_pairs=10), dict(block_pairs=10, max_pairs=5),
                   dict(block_pairs=1, max_pairs=5, confidence=1.0)):
        with pytest.raises(ValueError):
            racing.race(play, ["B"], book_pairs=30, **kwargs)
    with pytest.raises(ValueError, match="distinct"):
        racing.race(play, ["B", "B"], block_pairs=1, max_pairs=2, book_pairs=30)


def test_resumed_history_is_reused_and_must_align():
    calls = []
    history = {"B": [4] * 5, "C": [1] * 5}
    report = racing.race(scripted({"B": 4, "C": 1}, calls), ["B", "C"], block_pairs=5,
                         max_pairs=20, book_pairs=100, history=history)
    assert all(offset >= 5 for _, offset, _ in calls)
    assert report["winner"] == "B"
    with pytest.raises(ValueError, match="align"):
        racing.race(scripted({"B": 4}), ["B"], block_pairs=5, max_pairs=20, book_pairs=100,
                    history={"B": [4] * 3})


def test_interval_matches_paired_elo_interval():
    import elo
    import paired
    scores = [4, 3, 2, 2, 1, 3, 4, 2]
    lower, upper = racing.score_interval(scores, 0.95)
    elo_low, elo_high = paired.elo_ci95(scores)
    assert elo.score_to_elo(lower, 16) == pytest.approx(elo_low, abs=1e-6)
    assert elo.score_to_elo(upper, 16) == pytest.approx(elo_high, abs=1e-6)


def test_experiment_race_plays_saves_and_resumes(tmp_path, engine_bin, ci_tiny_bootstrap, monkeypatch):
    import shutil
    import subprocess

    import candidates
    import experiment
    from config import load_config
    from run_layout import REPO_ROOT, generation_dir, read_json, write_json_atomic

    work = tmp_path / "trials"
    cfg = load_config(REPO_ROOT / "pipeline/configs/ci_tiny.json")
    cfg["match"].update(sims=2, max_plies=20)
    plan = dict(run=str(tmp_path / "run"), generation=6, incumbent=5, config=cfg,
                trials={"A": [6, .1], "E": [6, .1], "F": [6, .1]})
    for name in plan["trials"]:
        folder = work / name
        folder.mkdir(parents=True)
        for f in candidates.FILES:
            shutil.copyfile(generation_dir(ci_tiny_bootstrap, 0) / f, folder / f)
        write_json_atomic(folder / "receipt.json", dict(candidate=name, plan=candidates.signature(plan),
                                                         files=candidates.artifacts(folder)))
    report = experiment.race(str(engine_bin), work, plan, "A", ["E", "F"],
                             block_pairs=1, max_pairs=2, confidence=0.95)
    assert report["pairs"] == 2 and report["control"] == "A"
    assert len(list((work / "race").glob("??-*.json"))) == 4
    saved = read_json(work / "race" / "race-A-EF.json")
    assert saved["scores"] == report["scores"]

    def refuse(*args, **kwargs):
        raise AssertionError("saved blocks must be reused")

    monkeypatch.setattr(subprocess, "run", refuse)
    again = experiment.race(str(engine_bin), work, plan, "A", ["E", "F"],
                            block_pairs=1, max_pairs=2, confidence=0.95)
    assert again["scores"] == report["scores"]
    with pytest.raises(ValueError, match="unavailable"):
        experiment.race(str(engine_bin), work, plan, "A", ["Z"], block_pairs=1, max_pairs=2,
                        confidence=0.95)

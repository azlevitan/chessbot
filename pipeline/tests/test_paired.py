"""The statistical unit is one pair, including when a match is resumed."""

from pathlib import Path
import json
import math
from types import SimpleNamespace

import pytest

from analysis_matches import match_rows
import evaluate
import paired
import pairing
from test_evaluate import arguments, report


def test_win_loss_pairs_have_binomial_profile_likelihood():
    # When only 0 and 2 points occur, maximizing the likelihood at each
    # constrained mean gives exactly the Bernoulli likelihood for entire pairs.
    scores = [0] * 35 + [4] * 65
    p1 = 1 / (1 + 10**(-40 / 400))
    expected = 65 * math.log(p1 / .5) + 35 * math.log((1-p1) / .5)
    assert paired.llr(scores, 0, 40) == pytest.approx(expected)
    for endpoint in paired.elo_ci95(scores):
        p = 1 / (1 + 10**(-endpoint / 400))
        loss = 65 * math.log(.65 / p) + 35 * math.log(.35 / (1-p))
        assert 2 * loss == pytest.approx(3.84145882)


def test_same_game_totals_different_pair_variance():
    # Each match has 100 wins and 100 losses. Only the second has sweeps.
    split, sweeps = [2] * 100, [0, 4] * 50
    assert 0 < paired.elo_ci95(split)[1] < paired.elo_ci95(sweeps)[1]
    assert paired.llr(split, 0, 40) < paired.llr(sweeps, 0, 40) < 0


@pytest.mark.parametrize("scores", [[], [True], [1.5], [-1], [5]])
def test_malformed_scores(scores):
    with pytest.raises(ValueError):
        paired.elo_ci95(scores)


def test_cap_and_early_stop_cover_one_sided_results():
    args = SimpleNamespace(elo0=0, elo1=40, alpha=.05, beta=.05, max_games=200)
    assert paired.decide([4, 4], args) is None
    assert paired.decide([4]*40, args)["reason"] == "sprt_accept"
    assert paired.decide([0]*40, args)["reason"] == "sprt_reject"
    for scores, promoted in (([4, 0]*50, False), ([4]*55 + [0]*45, True)):
        decision = paired.decide(scores, args)
        assert decision["promoted"] == promoted
        assert decision["reason"] == "max_games"
        assert sum(decision["pair_counts"]) == 100


def test_real_default_cap_nonstandard_blocks_and_analysis(tmp_path, engine_bin):
    # Very close hypotheses force all 200 games even for identical players.
    options = {"max-games": None, "block-games": 26, "max-plies": 8, "elo1": .01,
               "sims": 2, "out-dir": tmp_path / "match"}
    args = evaluate.parse_args(arguments(tmp_path, engine=engine_bin, a="uniform", b="uniform", **options))
    decision = evaluate.evaluate(args)
    assert decision["games"] == 200
    assert decision["pair_counts"] == [0, 0, 100, 0, 0]
    warnings = []
    rows, games = match_rows(tmp_path, 3, vars(args), "test", warnings)
    assert not warnings
    assert [r["opening_offset"] for r in rows] == list(range(0, 100, 13))
    assert rows[-1]["unique_openings"] == 100
    assert len({(g["opening"], g["white"]) for g in games}) == 200
    assert rows[-1]["llr"] == decision["llr"]
    assert [rows[-1]["elo_lo"], rows[-1]["elo_hi"]] == decision["elo_ci95"]
    args.decision.unlink()
    args.engine = "no engine needed to resume"
    assert evaluate.evaluate(args) == decision


def test_seeded_schedule_matches_one_continuous_random_match(tmp_path, engine_bin):
    def play(size):
        options = {"max-games": 22, "block-games": size, "max-plies": 18, "sims": 2,
                   "seed-base": 409, "elo1": .01}
        args = evaluate.parse_args(arguments(tmp_path / str(size), engine=engine_bin,
                                             a="random", b="random", **options))
        assert evaluate.evaluate(args)["games"] == 22
        return [{k: v for k, v in game.items() if k != "game"}
                for path in sorted(args.out_dir.glob("*.json"))
                for game in json.loads(path.read_bytes())["results"]]
    assert play(6) == play(22)
    assert len(set(pairing.opening_order(409))) == 500
    assert pairing.opening_order(409)[:11] != pairing.opening_order(410)[:11]


@pytest.mark.parametrize("key", ["opening", "white", "game", "result"])
def test_malformed_pairs_are_rejected_before_publication(tmp_path, monkeypatch, key):
    def run(command, **kwargs):
        options = dict(zip(command[2::2], command[3::2]))
        block = report(options)
        results = block["results"]
        results[2][key] = results[1 if key in ("white", "result") else 0][key]
        Path(options["--out"]).write_text(json.dumps(block))
    monkeypatch.setattr(evaluate, "measured_run", run)
    args = evaluate.parse_args(arguments(tmp_path))
    with pytest.raises(ValueError, match="game result"):
        evaluate.evaluate(args)
    assert not args.decision.exists() and not list(args.out_dir.iterdir())


def test_archived_repeat_warning_and_mixed_formats_stop(tmp_path):
    folder = tmp_path / "match"
    folder.mkdir()
    block = {"format": "chessbot-match-v1", "a_wins": 1, "draws": 0, "b_wins": 1,
             "games": 2, "results": [{"opening": 0, "white": c, "result": "1-0"} for c in "ab"]}
    for i in range(2):
        (folder / f"block_{i:02}.json").write_text(json.dumps(block))
    (folder / "block_02.json").write_text(json.dumps({**block, "format": pairing.FORMAT}))
    warnings = []
    rows, games = match_rows(tmp_path, 2, {}, "test", warnings)
    assert len(rows) == 2 and len(games) == 4
    assert rows[-1]["unique_openings"] == 1 and rows[-1]["pair_counts"] is None
    assert "repeated games" in " ".join(warnings)
    assert "stops here" in " ".join(warnings)


def test_inconsistent_decision_histograms_cannot_promote(tmp_path):
    from stage_support import decision_ready
    args = SimpleNamespace(elo0=0, elo1=40, alpha=.05, beta=.05, max_games=6)
    decision = paired.decide([4, 4, 2], args)
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(decision))
    assert decision_ready(path) == decision
    for bad in ([3, 0, 0, 0, 0], [0, 0, 1, 0, 3], [0, 0, True, 0, 2], [], None):
        path.write_text(json.dumps({**decision, "pair_counts": bad}))
        assert decision_ready(path) is None


def test_symmetric_hypotheses_do_not_promote_on_floating_point_noise():
    args = SimpleNamespace(elo0=-60, elo1=60, alpha=.05, beta=.05, max_games=200)
    decision = paired.decide([0, 4] * 50, args)
    assert decision["llr"] == 0 and decision["promoted"] is False

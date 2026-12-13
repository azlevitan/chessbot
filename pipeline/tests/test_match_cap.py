"""Explicitly migrate saved settings without touching published generations."""

import pytest

from config import load_config, normalize_config
from loop_lock import run_lock, LoopLockError
from run_layout import REPO_ROOT, read_run_json, write_run_json, generation_dir
from set_match_cap import update


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    write_run_json(root, {"best_gen": 2, "current_gen": 3, "stage": "selfplay",
                          "resign_threshold": -.95, "config": {
                              "selfplay": {"sims": 400},
                              "match": {"max_games": 400, "infer_batch": 32}}})
    return root


def test_cap_defaults_and_capacity():
    assert normalize_config({})["match"]["max_games"] == 200
    assert load_config(REPO_ROOT / "pipeline/configs/m1_overnight.json")["match"]["max_games"] == 200
    for cfg in ({"match": {"max_games": 1002}}, {"anchors": {"games": 1002}}):
        with pytest.raises(ValueError):
            normalize_config(cfg)


def test_preview_and_apply_preserve_all_other_settings_and_results(run, tmp_path):
    old = generation_dir(run, 2) / "decision.json"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"original")
    original = (run / "run.json").read_bytes()
    expected = read_run_json(run)
    backup = tmp_path / "before.json"
    assert "Preview" in update(run, None)
    assert (run / "run.json").read_bytes() == original
    update(run, backup)
    expected["config"]["match"]["max_games"] = 200
    assert read_run_json(run) == expected and backup.read_bytes() == original
    assert "Already" in update(run, backup)
    assert old.read_bytes() == b"original"


def test_no_overwrite_or_mid_generation_mutations(run, tmp_path):
    before = (run / "run.json").read_bytes()
    backup = tmp_path / "backup.json"
    with run_lock(run), pytest.raises(LoopLockError):
        update(run, backup)
    with pytest.raises(ValueError):
        update(run, run / "backup.json")
    backup.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        update(run, backup)
    gen = generation_dir(run, 3)
    gen.mkdir(parents=True)
    (gen / "generation.json").touch()
    with pytest.raises(ValueError, match="before self-play"):
        update(run, tmp_path / "other")
    assert before == (run / "run.json").read_bytes() and backup.read_bytes() == b"keep"

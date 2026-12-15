"""Exercise isolated diagnostic screening and ensure a pending trial stays ineligible."""
import shutil
import subprocess

import pytest

import candidates
import experiment
import screen_only
from config import load_config
from run_layout import generation_dir, read_json, write_json_atomic, REPO_ROOT


def test_diagnostic_match_keeps_pending_out_of_selection(tmp_path, engine_bin, ci_tiny_bootstrap):
    run = tmp_path / "run"
    work = tmp_path / "trials"
    a = work / "A"
    b = work / "B.pending"
    a.mkdir(parents=True)
    b.mkdir()
    run.mkdir()
    cfg = load_config(REPO_ROOT / "pipeline/configs/ci_tiny.json")
    cfg["match"].update(sims=2)
    initial = generation_dir(ci_tiny_bootstrap, 0)
    source = run / "supervised_val"
    pgn = (REPO_ROOT / "training/tests/fixtures/sample.pgn").read_bytes()
    subprocess.run([engine_bin, "convert-pgn", "--input", "-", "--out-dir", source,
                    "--chunk-samples", "100"], input=pgn * 2, check=True)
    holdout = run / "holdout.bin"
    subprocess.run([engine_bin, "selfplay", "--games", "4", "--sims", "2",
                    "--max-plies", "80", "--seed", "42", "--out", holdout], check=True)
    plan = dict(run=str(run), generation=1, incumbent=0, config=cfg,
                trials={"A": [6, .3], "B": [6, .1]}, holdout=str(holdout))
    for f in candidates.FILES:
        shutil.copyfile(initial / f, a / f)
    for f in candidates.TRAINED:
        shutil.copyfile(initial / f, b / f)
    hashes = candidates.artifacts(a)
    write_json_atomic(a / "receipt.json", dict(candidate="A", files=hashes,
                                                plan=candidates.signature(plan)))
    write_json_atomic(b / "trained.json", candidates.training_record(b, plan, "B"))
    evidence = dict(diagnostic_only=True, checkpoint=hashes["model.pt"], onnx=hashes["model.onnx"])
    write_json_atomic(b / "parity.json", evidence)
    screen_only.run(experiment.screen, engine_bin, work, plan, ["BA"], 2)
    folder, = work.glob("screen-only-*")
    assert read_json(folder / "BA-2.json")["diagnostic_only"]
    assert not list(folder.rglob("*.onnx"))
    assert not (work / "BA-2.json").exists() and not (work / "B").exists()
    assert candidates.checked(work, plan, "A")["files"] == hashes
    assert read_json(b / "parity.json") == evidence
    with pytest.raises(FileNotFoundError):
        candidates.select(work, plan, "B", True)
    with pytest.raises(FileNotFoundError):
        experiment.screen(engine_bin, work, plan, "BA", 2)
    assert not (generation_dir(run, 1) / "selection.json").exists()
    (b / "train.json").write_text("{}")
    with pytest.raises(ValueError, match="pending training changed"):
        screen_only.run(experiment.screen, engine_bin, work, plan, ["BA"], 2)

"""Exercise archive filtering and existing chunk boundaries with the Rust converter."""
from argparse import Namespace
import json
import subprocess
import zipfile

import pytest

import elite
from run_layout import read_json


def game(moves, white=2420, clock="180+0", termination="Normal"):
    return (f'[Event "Rated Blitz game"]\n[Date "2025.10.15"]\n[WhiteElo "{white}"]\n[BlackElo "2200"]\n'
            f'[Termination "{termination}"]\n[TimeControl "{clock}"]\n[Result "1-0"]\n\n'
            f'{moves} 1-0\n\n').encode()


def base_run(tmp_path, engine):
    run = tmp_path / "run"
    for kind, moves in (("supervised", "1. e4 e5 2. Nf3 Nc6"), ("supervised_val", "1. d4 d5")):
        subprocess.run([engine, "convert-pgn", "--input", "-", "--out-dir", run/kind,
                        "--chunk-samples", "3"], input=game(moves), check=True)
    return run


@pytest.fixture
def settings(tmp_path, engine_bin):
    folder = tmp_path / "games"
    folder.mkdir()
    return Namespace(run=base_run(tmp_path, engine_bin), engine=engine_bin, zips=folder,
                     out=tmp_path/"expanded", apply=False, target=100, test_games=1,
                     min_elo=2200, min_seconds=180, license="fixture")


def archive(path, data):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("__MACOSX/._ignored.pgn", b"")
        z.writestr("../../outside.PGN", b"ignored")
        z.writestr("nested/inside.PGN", data)


def test_preview_missing_clock(settings, capsys):
    a = settings
    header = game("1. e4 e5").replace(b'[TimeControl "180+0"]\n', b"")
    archive(a.zips / "missing.zip", header)
    elite.build(a)
    assert "first header lacks TimeControl" in capsys.readouterr().out
    assert not a.out.exists()


def test_elite_pool(settings):
    a = settings
    original = {p:p.read_bytes() for p in a.run.rglob("*") if p.is_file()}
    archive(a.zips/"month 1.zip", b"\xef\xbb\xbf" + b"".join([
        game("1. e4 {duplicate} e5 2. Nf3 Nc6"), game("1. d4 d5"),
        game("1. a3 a6", 2100), game("1. b3 b6", clock="60+0"),
        game("1. d4 c5", termination="Time forfeit"), game("1. e4 e6 2. Qxg8"),
        game("1. e4 c5"), game("1. Nf3 Nf6 2. Ng1 Ng8 3. c4 c6")]))
    archive(a.zips/"month 2.ZIP", game("1. e4 c5") + game("1. e4 c6", clock="120+2"))
    elite.build(a)
    assert not a.out.exists()
    a.apply = True
    elite.build(a)
    assert not (a.out.parent/"outside.PGN").exists()
    m = read_json(a.out/"manifest.json")
    assert (m["added"], m["total"], m["test_games"]) == (8, 12, 1)
    assert m["members"][0]["counts"] == dict(train=1, test=1, duplicate=2, rating=1,
                                              time_control=1, result_or_termination=1, illegal_moves=1)
    assert m["members"][0]["first_train_date"] == "2025.10.15"
    assert m["members"][1]["counts"] == dict(train=1, duplicate=1)
    assert all(p.read_bytes() == data for p, data in original.items())
    train, val = (elite.corpus(a.run / name)[0] for name in ("supervised", "supervised_val"))
    extra = elite.verified_extra(a.out, elite.fingerprints(train), elite.fingerprints(val))
    assert len(extra)==1 and extra[0].parent == a.out/"extra"
    with pytest.raises(ValueError, match="new output"):
        elite.build(a)
    extra[0].write_bytes(bytes(492*8))
    with pytest.raises(ValueError, match="changed"):
        elite.verified_extra(a.out, elite.fingerprints(train), elite.fingerprints(val))


def test_no_new_games_or_bad_zip(settings):
    a = settings
    a.apply = True
    archive(a.zips/"empty.zip", game("1. d4 d5"))
    with pytest.raises(ValueError, match="no new"):
        elite.build(a)
    assert not a.out.exists()
    (a.zips/"damaged.zip").write_bytes(b"truncated")
    with pytest.raises(zipfile.BadZipFile):
        elite.build(a)
    assert not a.out.exists()


def test_from_archives_to_challenger(settings, engine_bin, ci_tiny_bootstrap):
    import shutil
    import sys
    import distribute
    import experiment
    import shard_worker
    from config import load_config
    from run_layout import REPO_ROOT, read_run_json, write_run_json, generation_dir
    from window import training_seed

    a = settings
    archive(a.zips/"trial.zip", game("1. e4 c5") + game("1. e4 c6 2. d4 d5"))
    a.apply = True
    elite.build(a)
    run = a.run
    job, work = run.parent / "job", run.parent / "experiment"
    shutil.copytree(generation_dir(ci_tiny_bootstrap, 0), generation_dir(run, 0))
    cfg = load_config(REPO_ROOT/"pipeline/configs/ci_tiny.json")
    cfg["train"].update(steps=2, batch_size=4, steps_per_epoch=1)
    cfg["selfplay"].update(games=4, games_per_chunk=2, sims=2, max_plies=12)
    cfg["match"].update(sims=2, max_games=4)
    assert training_seed(cfg, 5) != training_seed(cfg, 4)
    write_run_json(run, dict(config=cfg, current_gen=1, best_gen=0, stage="selfplay",
                             resign_threshold=-.95))
    distribute.prepare(run, job, ["mac"])
    shard_worker.worker(job/"job.zip", job, "mac", engine_bin)
    distribute.collect(run, job, apply=True, weight=.5)
    generation = generation_dir(run, 1)
    baseline = (run/"run.json").read_bytes()

    def invoke(action, *args):
        return experiment.main([action, "--run", str(run), "--work", str(work), *map(str,args)])

    assert invoke("plan", "--pool", a.out) == 0
    plan = read_json(work/"plan.json")
    assert plan["holdout"] not in plan["replay"] and len(plan["replay"]) == 1
    assert invoke("train") == 0
    for name in "ABCD":
        summary = read_json(work/name/"train.json")
        assert summary["sources"][1]["samples"] == (8 if name == "D" else 4)
        assert summary["selfplay_val"]["samples"] > 0
        assert summary["blocks"] == (8 if name == "C" else 6)
        last = (work / name / summary["history_file"]).read_text().splitlines()[-1]
        assert json.loads(last)["summary_file"] == "train.json"
        assert summary["q_ratio"] == (.30 if name=="A" else .10)
        assert summary["sources"][0]["paths"] == plan["replay"]
    stamp = (work/"A"/"model.pt").stat().st_mtime_ns
    assert invoke("train", "--candidates", "A") == 0
    assert (work/"A"/"model.pt").stat().st_mtime_ns == stamp
    assert read_json(work/"A"/"train.json")["draw_counts"][0] == summary["draw_counts"][0]
    assert invoke("screen", "--games", 4) == 0
    assert read_json(work/"CB-4.json")["match"]["games"] == 4
    assert invoke("select", "--candidate", "C") == 0
    assert not (generation/"selection.json").exists()
    (work/"D"/"train.json").write_text("{}")
    assert invoke("select", "--candidate", "D", "--apply") == 1
    assert invoke("select", "--candidate", "C", "--apply") == 0
    assert invoke("select", "--candidate", "A", "--apply") == 1
    assert (run/"run.json").read_bytes() == baseline
    assert not (generation/"decision.json").exists()
    subprocess.run([sys.executable, REPO_ROOT/"pipeline/loop.py", "--engine", engine_bin,
                    "--run", run, "--until-gen", "1"], check=True, timeout=120)
    assert read_run_json(run)["current_gen"] == 2
    assert read_json(generation/"train.json")["candidate"] == "C"
    assert read_json(generation/"decision.json")["games"] == 4
    assert read_json(generation/"match/block_00.json")["book_sha256"] != read_json(
        work/"CB-4.json")["match"]["book_sha256"]


def test_legacy_empty_games_and_corrupt_continuation(settings, capfd):
    a = settings
    # Legacy converter counts completed zero-move games, including those
    # between two standard games that cross chunk boundaries.
    original = a.run / "supervised"
    new = a.run / "legacy"
    data = game("1. e4 e5 2. Nf3 Nc6") + game("") * 9 + game("1. c4 e5")
    subprocess.run([a.engine, "convert-pgn", "--input", "-", "--out-dir", new,
                    "--chunk-samples", "3"], input=data, check=True)
    original.rename(a.run / "backup")
    new.rename(original)
    archive(a.zips / "month.zip", game("1. c4 e5") + game("1. e4 e5 2. Nf3 Nc6")
            + game("1. d4 d5") + game("1. e4 c5") + game("1. e4 c6"))
    a.apply = True
    elite.build(a)
    assert "9 additional game counts" in capfd.readouterr().err
    assert read_json(a.out / "manifest.json")["members"][0]["counts"] == {
        "duplicate": 3, "train": 1, "test": 1}
    # Corrupt the first position of the continuation chunk.
    chunk = original / "chunk_000001.bin"
    content = bytearray(chunk.read_bytes())
    content[0] ^= 1
    chunk.write_bytes(content)
    a.out = a.run.parent / "invalid"
    with pytest.raises(ValueError, match="conversion failed|converter stopped"):
        elite.build(a)
    assert "discontinuous original game" in capfd.readouterr().err
    assert not a.out.exists()

"""Opt-in learning-process settings: validation, replay recency, flags, recipes."""
import json
import shutil
from pathlib import Path

import pytest

import candidates
import learning
import shards
from config import DEFAULTS, normalize_config
from run_layout import REPO_ROOT, generation_dir, read_json, write_json_atomic
from window import select_window, train_args


def chunk(directory: Path, index: int, samples: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / f"chunk_{index:06d}.bin"
    binary.write_bytes(bytes(492 * samples))
    binary.with_suffix(".json").write_text(json.dumps(
        {"format": "chessbot-chunk-v1", "kind": "selfplay", "samples": samples}))
    return binary


def test_absent_keys_leave_normalized_config_unchanged():
    cfg = normalize_config({})
    for section in ("selfplay", "train", "window"):
        assert set(cfg[section]) == set(DEFAULTS[section])


@pytest.mark.parametrize("section,values", [
    ("selfplay", {"opening_book": "engine/data/selfplay_openings.txt"}),
    ("selfplay", {"opening_book": "x", "opening_fraction": 1.5}),
    ("train", {"value_lambda": -0.1}),
    ("train", {"priority": {"alpha": -1}}),
    ("train", {"priority": {"alpha": 1, "gamma": 2}}),
    ("window", {"recency_decay": 0}),
    ("window", {"supervised_value_weight": -1}),
])
def test_invalid_learning_settings(section, values):
    with pytest.raises(ValueError):
        normalize_config({section: values})


def test_valid_learning_settings_round_trip():
    cfg = normalize_config({
        "selfplay": {"opening_book": "engine/data/selfplay_openings.txt", "opening_fraction": 0.2},
        "train": {"value_lambda": 0.95, "priority": {"alpha": 0.6}},
        "window": {"recency_decay": 0.7, "supervised_value_weight": 0.4}})
    assert cfg["train"]["value_lambda"] == 0.95 and cfg["window"]["recency_decay"] == 0.7


def test_recency_sources_weight_rows_by_age(tmp_path):
    paths = [chunk(tmp_path / f"gens/gen_000{g}/selfplay", 0, rows)
             for g, rows in ((3, 100), (2, 100), (1, 200))]
    sources = learning.recency_sources(paths, [100, 100, 200], 0.5, 0.5)
    assert [len(p) for p, _ in sources] == [1, 1, 1]
    raw = [100, 50, 50]  # rows * 0.5**age for ages 0, 1, 2
    assert [w for _, w in sources] == pytest.approx([0.5 * r / 200 for r in raw])
    uniform = learning.recency_sources(paths, [100, 100, 200], 0.5, 1.0)
    assert [w for _, w in uniform] == pytest.approx([0.125, 0.125, 0.25])
    with pytest.raises(ValueError, match="gen_NNNN"):
        learning.chunk_generation(tmp_path / "chunk_000000.bin")


def test_select_window_splits_only_when_recency_is_set(tmp_path):
    run = tmp_path / "run"
    for gen in (1, 2):
        chunk(generation_dir(run, gen) / "selfplay", 0, 10)
    chunk(run / "supervised", 0, 10)
    base = normalize_config({"window": {"supervised_weight": [0.5]}})
    plain = select_window(run, 2, base)
    assert [w for _, w in plain] == [0.5, 0.5] and len(plain[0][0]) == 2
    decayed = select_window(run, 2, normalize_config(
        {"window": {"supervised_weight": [0.5], "recency_decay": 0.5}}))
    assert [w for _, w in decayed] == pytest.approx([0.5 * 10 / 15, 0.5 * 5 / 15, 0.5])
    assert len(train_args(decayed)) == 6


def test_train_flags_index_active_sources():
    sources = [(["a"], 0.3), ([], 0.2), (["b"], 0.2), (["h"], 0.5)]
    cfg = {"train": {"value_lambda": 0.9, "min_outcome_weight": 0.2,
                     "priority": {"alpha": 0.5}}, "window": {"supervised_value_weight": 0.25}}
    flags = learning.train_flags(cfg, sources, {3})
    assert flags == ["--value-lambda", "0.9", "--min-outcome-weight", "0.2",
                     "--source-value-weights", "1.0,1.0,0.25",
                     "--priority-alpha", "0.5", "--priority-mix", "0.5", "--priority-beta", "1.0",
                     "--priority-sources", "0,1"]
    assert learning.train_flags({"train": {}, "window": {}}, sources, {3}) == []


def test_opening_settings_reach_engine_flags_plan_and_validation():
    sp = {"opening_book": "engine/data/selfplay_openings.txt", "opening_fraction": 0.25}
    path = REPO_ROOT / sp["opening_book"]
    assert learning.opening_flags(sp) == ["--opening-book", str(path), "--opening-fraction", "0.25"]
    digest = learning.book_digest(sp["opening_book"])
    assert learning.opening_expected(sp) == {"opening_book": digest, "opening_fraction": 0.25}
    assert learning.opening_flags({}) == [] and learning.opening_expected({}) == {}
    cfg = normalize_config({"selfplay": sp})
    assert shards.settings(cfg)["opening_book"] == sp["opening_book"]
    assert "opening_book" not in shards.settings(normalize_config({}))
    plan = {"selfplay": shards.settings(cfg), "generation": 3, "seed": 0,
            "opening_book_sha256": digest}
    assert shards.expected(plan, 0)["opening_book"] == digest


def test_recipes_freeze_defaults_and_reject_bad_fields():
    cfg = normalize_config({})
    recipes = candidates.normalize_recipes(
        {"A": {"q_ratio": 0.1, "human": "extra"}, "E": {"q_ratio": 0.1, "value_lambda": 0.95}},
        cfg, extra=["x"])
    assert recipes["A"] == {"blocks": 6, "human": "extra", "steps": 4000, "q_ratio": 0.1}
    assert candidates.normalize_recipes(recipes, cfg, ["x"]) == recipes  # idempotent on resume
    for bad in ({"../AB": {"q_ratio": 0.1}}, {"A": {"q_ratio": 0.1, "lr": 1}},
                {"A": {"q_ratio": 0.1, "human": "extra"}}, {"A": {"q_ratio": 0.1, "value_lambda": 2}},
                {"A": {}}):
        with pytest.raises(ValueError):
            candidates.normalize_recipes(bad, cfg, extra=[])
    legacy = {"trials": {"D": [6, 0.1]}, "config": {"train": {"steps": 4000}}}
    assert candidates.recipe(legacy, "D") == {"blocks": 6, "q_ratio": 0.1, "human": "extra", "steps": 4000}


def test_recipe_training_passes_budget_sources_and_options(tmp_path, ci_tiny_bootstrap, monkeypatch):
    run, work = ci_tiny_bootstrap, tmp_path / "work"
    work.mkdir()
    replay = [chunk(tmp_path / f"gens/gen_000{g}/selfplay", 0, 10) for g in (2, 1)]
    plan = dict(run=str(run), config={"train": {"steps": 20}}, incumbent=0,
                human=["human.bin"], extra=[], replay=[str(p) for p in replay],
                trials={"F": [6, 0.1]}, holdout="holdout", seed=4,
                recipes={"F": {"blocks": 6, "human": "base", "steps": 7, "q_ratio": 0.1,
                               "value_lambda": 0.9, "recency_decay": 0.5,
                               "supervised_value_weight": 0.3}})
    seen = {}

    def process(script, *args):
        if script != "train.py":
            raise AssertionError(script)
        seen["args"] = [str(a) for a in args]
        stage = Path(args[args.index("--out") + 1]).parent
        shutil.copyfile(generation_dir(run, 0) / "model.pt", stage / "model.pt")
        write_json_atomic(stage / "train.json", dict(blocks=6, steps=7))
        (stage / "train_history.jsonl").write_text("{}\n")

    monkeypatch.setattr(candidates, "training_process", process)
    candidates.train_pending(work, work / "F.pending", plan, "F")
    args = seen["args"]
    assert args[args.index("--steps") + 1] == "7"
    assert args.count("--source") == 3
    assert args[args.index("--value-lambda") + 1] == "0.9"
    assert args[args.index("--source-value-weights") + 1] == "1.0,1.0,0.3"
    weights = [a.rsplit(":", 1)[1] for a, b in zip(args, args[1:]) if a == "--source" for a in [b]]
    assert [float(w) for w in weights] == pytest.approx([0.5 * 2 / 3, 0.5 / 3, 0.5])
    assert read_json(work / "F.pending" / "trained.json")["candidate"] == "F"

"""Opt-in learning-process options: lambda targets, value weights, priorities, drift."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import train
from data.chunk_dataset import ChunkDataset
from data.replay_buffer import open_samples
from data.sampler import WeightedSourceSampler
from data.targets import TrainingTargets, game_lengths, lambda_targets, soft_q
from losses import total_loss
from priorities import importance_weights, probabilities

SCRIPT = Path(train.__file__)


@pytest.fixture(scope="module")
def selfplay_chunk(engine_bin, tmp_path_factory):
    path = tmp_path_factory.mktemp("selfplay") / "chunk_000000.bin"
    subprocess.run([str(engine_bin), "selfplay", "--model", "uniform", "--games", "3",
                    "--sims", "8", "--max-plies", "30", "--seed", "4", "--out", str(path)],
                   check=True, capture_output=True)
    return path


@pytest.fixture(scope="module")
def human_chunk(engine_bin, tmp_path_factory):
    path = tmp_path_factory.mktemp("human") / "chunk_000000.bin"
    pgn = Path(__file__).parent / "fixtures/sample.pgn"
    subprocess.run([str(engine_bin), "convert-pgn", "--input", str(pgn), "--out", str(path)],
                   check=True, capture_output=True)
    return path


def legacy_copy(path, directory):
    """The same chunk as written before game_samples existed."""
    copy = directory / path.name
    copy.write_bytes(path.read_bytes())
    meta = json.loads(path.with_suffix(".json").read_text())
    del meta["game_samples"]
    copy.with_suffix(".json").write_text(json.dumps(meta))
    return copy


def test_lambda_recursion_matches_hand_computation():
    # One three-ply game won by the side to move at the last row.
    q = np.array([0.2, -0.4, 0.6], dtype=np.float32)
    outcome = np.array([2, 0, 2], dtype=np.uint8)
    lam = 0.5
    targets, weights = lambda_targets(q, outcome, np.array([3]), lam)
    last = np.array([0, 0, 1], dtype=np.float32)
    middle = ((1 - lam) * soft_q(q[2:3])[0] + lam * last)[::-1]
    first = ((1 - lam) * soft_q(q[1:2])[0] + lam * middle)[::-1]
    np.testing.assert_allclose(targets, np.stack([first, middle, last]), atol=1e-6)
    np.testing.assert_allclose(targets.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(weights, [0.25, 0.5, 1.0])
    one_hot, ones = lambda_targets(q, outcome, np.array([3]), 1.0)
    np.testing.assert_array_equal(one_hot, np.eye(3, dtype=np.float32)[outcome])
    np.testing.assert_array_equal(ones, 1.0)


def test_games_do_not_bootstrap_across_boundaries():
    q = np.array([0.5, -0.5, 0.9], dtype=np.float32)
    outcome = np.array([2, 0, 1], dtype=np.uint8)
    targets, _ = lambda_targets(q, outcome, np.array([2, 1]), 0.0)
    np.testing.assert_allclose(targets[2], [0, 1, 0])  # second game's only row keeps its outcome
    np.testing.assert_allclose(targets[0], soft_q(q[1:2])[0][::-1])


def test_game_lengths_from_sidecar_and_legacy_start_detection(selfplay_chunk, tmp_path):
    listed = game_lengths(selfplay_chunk)
    assert len(listed) == 3 and listed.sum() == len(open_samples(selfplay_chunk))
    np.testing.assert_array_equal(game_lengths(legacy_copy(selfplay_chunk, tmp_path)), listed)
    meta_path = tmp_path / "chunk_000000.json"
    meta = json.loads(meta_path.read_text())
    meta["games"] = 4
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="cannot recover game boundaries"):
        game_lengths(tmp_path / "chunk_000000.bin")


def test_targets_apply_to_selfplay_rows_only(selfplay_chunk, human_chunk):
    dataset = ChunkDataset([selfplay_chunk, human_chunk])
    selfplay_rows = len(open_samples(selfplay_chunk))
    ranges = [(0, selfplay_rows), (selfplay_rows, len(dataset))]
    targets = TrainingTargets(dataset, ranges, value_lambda=0.8, source_value_weights=[1.0, 0.25])
    batch = targets.__getitems__(list(range(len(dataset))))
    human = slice(selfplay_rows, None)
    np.testing.assert_array_equal(batch["wdl_target"][human].numpy(),
                                  F.one_hot(batch["wdl"][human], 3).numpy())
    records = open_samples(selfplay_chunk)
    expected, _ = lambda_targets(records["q_value"], records["outcome_wdl"],
                                 game_lengths(selfplay_chunk), 0.8)
    np.testing.assert_array_equal(batch["wdl_target"][:selfplay_rows].numpy(), expected)
    np.testing.assert_array_equal(batch["value_weight"].numpy(),
                                  [1.0] * selfplay_rows + [0.25] * (len(dataset) - selfplay_rows))
    assert 0 < targets.outcome_weight(0.3) < 0.7
    plain = TrainingTargets(dataset, ranges)
    assert set(plain.__getitems__([0, 1])) == set(dataset.__getitems__([0, 1]))


def test_inert_training_targets_reproduce_legacy_loss(selfplay_chunk):
    torch.manual_seed(0)
    dataset = ChunkDataset([selfplay_chunk])
    batch = dataset.__getitems__(list(range(16)))
    policy, wdl = torch.randn(16, 4168), torch.randn(16, 3)
    legacy = total_loss(policy, wdl, batch, 0.3)
    batch["value_weight"] = torch.ones(16)
    batch["sample_weight"] = torch.ones(16)
    batch["wdl_target"] = F.one_hot(batch["wdl"], 3).float()
    weighted = total_loss(policy, wdl, batch, 0.3, training_targets=True)
    for a, b in zip(legacy, weighted):
        torch.testing.assert_close(a, b)
    assert all(torch.equal(a, b) for a, b in zip(legacy, total_loss(policy, wdl, batch, 0.3)))
    batch["value_weight"] = torch.zeros(16)
    _, p_loss, v_loss = total_loss(policy, wdl, batch, 0.3, training_targets=True)
    assert float(v_loss) == 0 and torch.equal(p_loss, legacy[1])


def test_prioritized_sampler_frequencies_and_importance_weights():
    probs = probabilities(np.array([0.0, 1.0, 3.0, 0.0]), alpha=1.0, mix=0.5)
    np.testing.assert_allclose(probs.sum(), 1.0)
    sampler = WeightedSourceSampler([(10, 14), (14, 20)], [1.0, 0.0], 40_000, 3,
                                    row_probabilities={0: probs})
    counts = np.bincount(np.array(list(sampler)) - 10, minlength=4) / 40_000
    np.testing.assert_allclose(counts, probs, atol=0.01)
    weights = importance_weights(probs, 1.0)
    assert weights.max() == 1.0 and np.all(weights > 0)
    np.testing.assert_array_equal(importance_weights(np.full(5, 0.2), 1.0), 1.0)
    uniform = list(WeightedSourceSampler([(0, 50), (50, 60)], [0.5, 0.5], 500, 9))
    again = list(WeightedSourceSampler([(0, 50), (50, 60)], [0.5, 0.5], 500, 9, row_probabilities={}))
    assert uniform == again


def run(directory, *args):
    out = directory / "model.pt"
    command = [sys.executable, str(SCRIPT), "--out", str(out), "--steps", "6",
               "--batch-size", "8", "--steps-per-epoch", "3", "--device", "cpu",
               "--q-ratio", "0.3", *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True)
    return result, (json.loads((directory / "train.json").read_text())
                    if result.returncode == 0 else None)


def test_trainer_runs_every_option_and_reports_drift(selfplay_chunk, human_chunk, tmp_path):
    base = ("--source", f"{selfplay_chunk}:0.5", "--source", f"{human_chunk}:0.5",
            "--val", human_chunk, "--val-samples", "8")
    result, plain = run(tmp_path / "plain", *base)
    assert result.returncode == 0, result.stderr
    assert "value_lambda" not in plain and "priority" not in plain
    assert set(plain["value_drift"]) == {"tolerance", "human", "alarm"}
    result, summary = run(tmp_path / "all", *base, "--value-lambda", "0.9",
                          "--source-value-weights", "1,0.4", "--priority-alpha", "0.6",
                          "--priority-sources", "0", "--drift-tolerance", "0")
    assert result.returncode == 0, result.stderr
    assert summary["value_lambda"] == 0.9 and summary["source_value_weights"] == [1.0, 0.4]
    assert summary["priority"]["sources"] == [0]
    assert summary["priority_summary"]["sources"]["0"]["rows"] == len(open_samples(selfplay_chunk))
    assert 0 < summary["outcome_weight"] <= 0.7
    history = [json.loads(line) for line in (tmp_path / "all/train_history.jsonl").read_text().splitlines()]
    assert history[0]["metadata"]["value_lambda"] == 0.9


def test_outcome_anchor_guard_and_option_validation(selfplay_chunk, tmp_path):
    result, _ = run(tmp_path / "low", "--source", selfplay_chunk, "--value-lambda", "0.1",
                    "--min-outcome-weight", "0.5")
    assert result.returncode != 0 and "outcome weight" in result.stderr
    for bad in (("--value-lambda", "1.5"), ("--source-value-weights", "1,1"),
                ("--priority-sources", "0"), ("--priority-alpha", "1", "--priority-sources", "3")):
        result, _ = run(tmp_path / "bad", "--source", selfplay_chunk, *bad)
        assert result.returncode == 2, bad


def test_value_drift_alarm():
    before = {"wdl_brier": 0.50}
    report = train.value_drift(before, {"wdl_brier": 0.52}, before, {"wdl_brier": 0.49}, 0.01)
    assert report["alarm"] and report["human"]["change"] == pytest.approx(0.02)
    assert not train.value_drift(before, {"wdl_brier": 0.505}, None, None, 0.01)["alarm"]

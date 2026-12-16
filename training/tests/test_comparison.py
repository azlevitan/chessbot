"""Offline depth and common replay invariants for Gen 5."""
import hashlib
import struct

import torch

from checkpoint import deepen, load_checkpoint, save_checkpoint
from data.sampler import WeightedSourceSampler
from models.net import ChessNet


def test_longer_budgets_hash_the_same_draws_even_inside_a_sampling_block():
    budgets = [4013, 8192, 12991]
    hashes = {}
    for n in budgets:
        sampler = WeightedSourceSampler([(0, 500), (500, 1500)], [.5, .5], n, seed=5,
                                        prefixes=[k for k in budgets if k <= n])
        draws = list(sampler)
        hashes[str(n)] = hashlib.sha256(struct.pack(f"<{n}q", *draws)).hexdigest()
        assert sampler.draw_hashes == hashes


def test_held_replay_stream_identical_with_larger_human_pool():
    def stream(n):
        return list(WeightedSourceSampler([(0, 431), (431, 431+n)], [.5,.5], 10000, seed=4))
    small, large = stream(4194402), stream(16000000)
    assert [(i,x) for i,x in enumerate(small) if x < 431] == [
        (i,x) for i,x in enumerate(large) if x < 431]
    assert small != large


def test_draw_tracking_is_exact_and_does_not_change_sampling():
    args = ([(0, 12), (12, 13000)], [.5, .5], 10001, 4)
    tracked = WeightedSourceSampler(*args, track_draws=True)
    draws = list(tracked)
    assert draws == list(WeightedSourceSampler(*args))
    for (start, end), counts in zip(args[0], tracked.draw_counts, strict=True):
        sample = [x for x in draws if start <= x < end]
        assert counts == dict(draws=len(sample), distinct=len(set(sample)))


def test_warm_start_and_gradients(tmp_path):
    model = ChessNet().eval()
    x = torch.rand(4, 18, 8, 8)
    with torch.no_grad():
        reference = model(x)
        deepen(model)
        assert all(torch.equal(a, b) for a,b in zip(reference, model(x)))
        save_checkpoint(model, tmp_path/"model.pt")
        model = load_checkpoint(tmp_path/"model.pt")
        assert len(model.trunk) == 8
        assert all(torch.equal(a, b) for a,b in zip(reference, model(x)))
    optimizer = torch.optim.SGD(model.train().parameters(), lr=.01)
    for step in range(2):
        optimizer.zero_grad()
        model(x)[1].sum().backward()
        for block in model.trunk[-2:]:
            weight = block.conv2[1].weight if step == 0 else block.conv1[0].weight
            assert weight.grad.abs().sum() > 0
        optimizer.step()

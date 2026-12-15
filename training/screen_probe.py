"""Temporary diagnostic graphs only. Never create a trial receipt or promote a model."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch

import export_onnx as exporter
from onnx_parity import PARITY_RTOL
from parity_diagnostics import compare_case
from trial_diagnostics import batches, session, sha


def check_batch(normal, high, runtime, mask, size):
    """Keep the ordinary bounds apart from bounded synthetic batch-7 raw drift."""
    stress = mask is None and size == 7
    metrics = {}
    for name, ref, got in (("torch_vs_onnx", normal, runtime),
                           ("fp64_vs_torch", high, normal), ("fp64_vs_onnx", high, runtime)):
        result = compare_case(ref, got, mask, rtol=PARITY_RTOL if mask is None else 0.)
        if result["failure_kind"] not in (None, "numerical") or len(ref[0]) != size:
            raise ValueError(f"{name}: invalid output contract")
        # Two independently bounded float32 results can round in opposite
        # directions. Each must separately agree with the same float64 network.
        limit = (4 if name == "torch_vs_onnx" else 2) if stress else 1
        for head, row in result["heads"].items():
            ratio = row["raw_worst_scaled_error"]
            if (ratio is None or ratio > limit or row["raw_arithmetic_overflow"]
                    or row["probability_violation_count"] or row.get("argmax_flips", 0)):
                raise ValueError(f"{name} {head} outside diagnostic bounds: {row}")
        if mask is None and not np.array_equal(ref[0].argmax(1), got[0].argmax(1)):
            raise ValueError(f"{name}: synthetic policy top choice changed")
        if not stress and not result["gate_pass"]:
            raise ValueError(result["error"])
        metrics[name] = result
    return metrics


@torch.no_grad()
def verify(model, runtime, human, holdout):
    precise = deepcopy(model).double().eval()
    reports = {}
    with torch.backends.nnpack.flags(enabled=False):
        for label, source in (("human", human), ("selfplay", holdout)):
            if len(exporter.load_parity_positions(source)["planes"]) < 64:
                raise ValueError(f"need 64 {label} samples for diagnostic screening")
            for kind, x, mask in batches(source):
                if kind == "random" and label == "selfplay":
                    continue
                key = f"{kind if kind == 'random' else label}-{len(x)}"
                normal = [t.numpy() for t in model(x)]
                high = [t.numpy() for t in precise(x.double())]
                got = runtime.run(exporter.OUTPUT_NAMES, {exporter.INPUT_NAME: x.numpy()})
                try:
                    stats = check_batch(normal, high, got, mask, len(x))
                except ValueError as error:
                    raise ValueError(f"{key}: {error}") from error
                reports.setdefault(key, []).append(stats)
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "human", "holdout", "directory"):
        p.add_argument("--" + field, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.directory.mkdir()
    graph = args.directory / "screen-only.onnx"
    model = exporter.load_checkpoint(args.checkpoint)
    exporter.export_onnx(model, graph, fold=False)
    exporter.check_contract(graph)
    rows = verify(model, session(graph, True), args.human, args.holdout)
    report = dict(diagnostic_only=True, checkpoint=sha(args.checkpoint), onnx=sha(graph),
                  cases=rows, torch=str(torch.__version__))
    with (args.directory / "checks.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("Diagnostic checks passed. This graph cannot be selected for promotion.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, AssertionError) as error:
        sys.exit(f"Screening stopped: {error}")

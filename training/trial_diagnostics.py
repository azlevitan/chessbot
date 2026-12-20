"""Read-only analysis of a rejected comparison export. Never publishes a model."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import export_onnx as exporter
from parity_diagnostics import compare_case


def batches(source):
    rng = torch.Generator().manual_seed(0)
    for size in (1, 7):
        yield "random", torch.rand(size, exporter.IN_PLANES, 8, 8, generator=rng), None
    positions = exporter.load_parity_positions(source)
    planes = positions["planes"]
    for size in (1, 7, 32):
        for start in range(0, len(planes), size):
            idx = torch.arange(start, start + size) % len(planes)
            yield "real", planes[idx], positions["legal_mask"][idx].numpy()


def session(path, optimized):
    # Match export_onnx.main for the first session. The second isolates ORT optimizations.
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    if optimized:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("optimization.disable_specified_optimizers", "ConvBNFusion")
    else:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def summarize(rows):
    heads = [h for row in rows for h in row["heads"].values()]
    return dict(passed=all(row["gate_pass"] for row in rows),
                raw_errors=sum(h.get("raw_violation_count", 0) for h in heads),
                probability_errors=sum(h.get("probability_violation_count", 0) for h in heads),
                argmax_flips=sum(h.get("argmax_flips", 0) for h in heads),
                max_abs=max((h.get("raw_max_abs_error") or 0 for h in heads), default=None))


@torch.no_grad()
def probe(model, sessions, source):
    precise = deepcopy(model).double().eval()
    rows = {}
    with torch.backends.nnpack.flags(enabled=False):
        for kind, x, mask in batches(source):
            normal = [t.numpy() for t in model(x)]
            high = [t.numpy() for t in precise(x.double())]
            prod, plain = [s.run(exporter.OUTPUT_NAMES, {exporter.INPUT_NAME: x.numpy()})
                           for s in sessions]
            cases = rows.setdefault(f"{kind}-{len(x)}", {})
            for label, ref, got in (("torch_vs_onnx", normal, prod), ("fp64_vs_torch", high, normal),
                                    ("fp64_vs_onnx", high, prod), ("torch_vs_unoptimized", normal, plain)):
                result = compare_case(ref, got, mask, rtol=exporter.PARITY_RTOL if mask is None else 0.,
                                      synthetic_policy=mask is None)
                cases.setdefault(label, []).append(result)
    return {key: {label: dict(summary=summarize(reports), batches=reports)
                  for label, reports in group.items()} for key, group in rows.items()}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "onnx", "source", "out"):
        p.add_argument("--" + field, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = exporter.load_checkpoint(args.checkpoint)
    sessions = [session(args.onnx, optimized) for optimized in (True, False)]
    cases = probe(model, sessions, args.source)
    report = dict(diagnostic_only=True, torch=torch.__version__, numpy=np.__version__,
                  onnxruntime=ort.__version__, checkpoint=sha(args.checkpoint),
                  onnx=sha(args.onnx), cases=cases)
    with args.out.open("x") as dest:
        json.dump(report, dest, allow_nan=False)
    print("Diagnostic only. Export remains rejected. Counts include repeated rows for padding.")
    for key, group in cases.items():
        for label, detail in group.items():
            if label == "torch_vs_onnx" or not group["torch_vs_onnx"]["summary"]["passed"]:
                print(key, label, json.dumps(detail["summary"]))


if __name__ == "__main__":
    main()

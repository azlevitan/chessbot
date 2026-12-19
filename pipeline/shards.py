"""Portable self-play assignments. No trainer, dataset, credentials or local paths in the bundle."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import zipfile

from config import DEFAULTS, normalize_config
import learning
from run_layout import REPO_ROOT, generation_dir, read_json

BOOK = "selfplay_openings.txt"
WORKERS = ("mac", "colab", "kaggle")
FORMAT = "chessbot-selfplay-plan-v1"
RECORD = 492


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def implementation():
    # Independent of executable bits and unrelated files in a local checkout.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "engine/Cargo.toml", "engine/Cargo.lock",
         "engine/data/openings.txt", "engine/data/selfplay_openings.txt",
         "engine/data/benchmark.txt", "engine/data/confirmation.txt", "engine/src/*.rs", ":(glob)pipeline/*.py"],
        cwd=REPO_ROOT, text=True)
    paths = [name for name in tracked.split("\0") if name]
    return digest(canonical({name: digest((REPO_ROOT / name).read_bytes()) for name in paths}))


def settings(cfg):
    # normalize_config preserves unknown properties. Only ship engine inputs.
    sp = cfg["selfplay"]
    allowed = set(DEFAULTS["selfplay"]) | {"infer_batch", *learning.OPENING_KEYS}
    result = {k: v for k, v in sp.items() if k in allowed and v is not None}
    if "opening_book" in result:
        result["opening_book"] = "engine/data/" + BOOK
    return result


def verify_import(candidate, model, cfg, gen):
    """Recheck the inputs and imported files before the loop reuses them."""
    path = candidate / "distributed.json"
    if not path.exists():
        return
    report = read_json(path)
    plan = report["plan"]
    require(plan["generation"] == gen and cfg["seed"] == plan["seed"]
            and settings(cfg) == plan["selfplay"] and digest(model.read_bytes()) == plan["model_sha256"],
            "distributed self-play model or settings changed after import")
    if "opening_book" in plan["selfplay"]:
        require(learning.book_digest(cfg["selfplay"]["opening_book"]) == plan["opening_book_sha256"],
                "distributed opening book changed after import")
    for receipt in report["workers"]:
        for entry in receipt["chunks"]:
            binary = candidate / "selfplay" / f"chunk_{entry['index']:06}.bin"
            require(digest(binary.read_bytes()) == entry["sha256"]
                    and digest(binary.with_suffix(".json").read_bytes()) == entry["imported_metadata_sha256"],
                    f"imported chunk changed: {binary}")


def model_path(run, state):
    return generation_dir(run, state["best_gen"]) / "model.onnx"


def make_plan(run, state, workers):
    gen, best = state["current_gen"], state["best_gen"]
    require(state["stage"] == "selfplay" and 0 <= best < gen, "expected an unstarted selfplay stage")
    cfg = normalize_config(state["config"])
    sp = settings(cfg)
    n = (sp["games"] + sp["games_per_chunk"] - 1) // sp["games_per_chunk"]
    require(1 <= len(workers) <= n and all(w in WORKERS for w in workers), "invalid worker schedule")
    require(n <= 1000, "chunk seeds would overlap the next generation")
    require(1_000_000 * gen + 1000 * (n - 1) + cfg["seed"] + sp["games_per_chunk"] <= 2**64,
            "game seed overflows u64")
    model = model_path(run, state)
    require(model.is_file() and 0 < model.stat().st_size <= 256 * 2**20, "missing or oversized ONNX")
    return {"format": FORMAT, "revision": revision(), "source_sha256": implementation(),
            "state_sha256": digest(canonical(state)), "generation": gen, "incumbent": best,
            "model_sha256": digest(model.read_bytes()), "seed": cfg["seed"], "selfplay": sp,
            "threshold": state["resign_threshold"], "workers": workers,
            "owners": [workers[i % len(workers)] for i in range(n)],
            **({"opening_book_sha256": learning.book_digest(cfg["selfplay"]["opening_book"])}
               if sp.get("opening_book") is not None else {})}


def expected(plan, index):
    sp = plan["selfplay"]
    size = sp["games_per_chunk"]
    return {"format": "chessbot-chunk-v1", "kind": "selfplay", "model": "model.onnx",
            "games": min(size, sp["games"] - index * size),
            "seed": plan["generation"] * 1_000_000 + plan["seed"] + 1000 * index,
            **{k: sp[k] for k in ("sims", "max_plies", "temp_plies")},
            **learning.opening_expected(sp, plan.get("opening_book_sha256"))}


def member(z, name, limit):
    info = z.getinfo(name)
    require(info.file_size <= limit, f"{name} exceeds size bound")
    with z.open(info) as f:
        payload = f.read(limit + 1)
    require(len(payload) == info.file_size, f"bad size for {name}")
    return payload


def load_bundle(path, destination):
    book = None
    if path.is_dir():  # Kaggle may unpack uploaded archives.
        plan = read_json(path / "plan.json")
        require((path / "model.onnx").stat().st_size <= 256 * 2**20, "model too large")
        model = (path / "model.onnx").read_bytes()
        if "opening_book_sha256" in plan:
            require((path / BOOK).stat().st_size <= 16 * 2**20, "book too large")
            book = (path / BOOK).read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            plan = json.loads(member(z, "plan.json", 2**20))
            names = ["model.onnx", "plan.json"]
            if "opening_book_sha256" in plan:
                names.append(BOOK)
                book = member(z, BOOK, 16 * 2**20)
            require(sorted(z.namelist()) == names, "unexpected bundle contents")
            model = member(z, "model.onnx", 256 * 2**20)
    require(("opening_book" in plan["selfplay"]) == (book is not None), "missing book")
    if book is not None:
        require(digest(book) == plan["opening_book_sha256"], "book checksum mismatch")
        (destination / BOOK).write_bytes(book)
    require(plan["format"] == FORMAT and plan["model_sha256"] == digest(model), "wrong model or plan")
    require(plan["revision"] == revision() and plan["source_sha256"] == implementation(),
            "worker code differs from coordinator, use the bundle's revision")
    (destination / "model.onnx").write_bytes(model)
    return plan


def validate_chunk(plan, idx, info, data):
    want = expected(plan, idx)
    require(canonical({k: info.get(k) for k in want}) == canonical(want),
            f"chunk {idx} metadata or seed mismatch")
    require(learning.valid_games(info, want), f"invalid game metadata for chunk {idx}")
    n, samples = want["games"], info["samples"]
    require(type(samples) is int and n <= samples <= n * want["max_plies"]
            and len(data) == samples * RECORD, f"invalid chunk {idx} size")
    for section, fields in (("results", "white black draw"),
                            ("terminations", "checkmate resign rule_draw repetition insufficient_material ply_cap")):
        counts = info[section]
        require(set(counts) == set(fields.split())
                and all(type(v) is int and v >= 0 for v in counts.values())
                and sum(counts.values()) == n, f"invalid {section} in chunk {idx}")
    audit = info["resign"]
    played, false = audit["playthrough_games"], audit["false_positives"]
    require(type(played) is type(false) is int and 0 <= false <= played <= n
            and audit["consecutive"] == plan["selfplay"]["resign_consecutive"]
            and math.isclose(audit["threshold"], plan["threshold"], abs_tol=1e-7),
            f"bad resignation audit for chunk {idx}")
    # Check the shared wire contract, never reconstruct chess positions in Python.
    for start in range(0, len(data), RECORD):
        flags, ep, clock, label, q = struct.unpack_from("<BBBBf", data, start + 96)
        require(flags < 32 and (40 <= ep <= 47 if flags & 16 else ep == 0) and clock <= 100,
                f"invalid position fields in chunk {idx}")
        count, = struct.unpack_from("<I", data, start + 488)
        require(label <= 2 and -1.00001 <= q <= 1.00001 and 1 <= count <= 64,
                f"invalid record in chunk {idx}")
        require(data[start+104+6*count:start+488] == struct.pack("<Hf", 65535, 0.) * (64-count),
                f"invalid policy padding in chunk {idx}")
        prev, mass = -1, 0.
        for move, prob in struct.iter_unpack("<Hf", data[start+104:start+104+6*count]):
            require(prev < move < 4168 and 0 <= prob <= 1, f"invalid policy in chunk {idx}")
            prev, mass = move, mass + prob
        require(abs(mass - 1) < 1e-4, f"invalid probability mass in chunk {idx}")


def output_name(plan, worker):
    return f"{worker}-{digest(canonical(plan))[:12]}.zip"


def read_results(path, plan, worker, dest):
    """Validate before accepting any chunk. No archive member controls a destination path."""
    with zipfile.ZipFile(path) as z:
        receipt = json.loads(member(z, "receipt.json", 2**20))
        require(receipt["plan_sha256"] == digest(canonical(plan)) and receipt["worker"] == worker,
                "results belong to a different job or worker")
        expected_names = ["receipt.json"]
        seen = set()
        for entry in receipt["chunks"]:
            i = entry["index"]
            require(type(i) is int and i not in seen and 0 <= i < len(plan["owners"])
                    and plan["owners"][i] == worker, "duplicate or unassigned chunk")
            seen.add(i)
            require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                        for v in (entry["seconds"], entry["started_unix"])), "invalid worker timing")
            require(entry["provider"] in ("auto", "cpu", "coreml", "cuda") and
                    (entry["provider"] != "cuda" or entry["cuda_verified"] is True),
                    "unverified execution provider")
            stem = f"chunk_{i:06}"
            expected_names.extend([stem + ".bin", stem + ".json"])
            meta = member(z, stem + ".json", 65536)
            want = expected(plan, i)
            data = member(z, stem + ".bin", RECORD * want["games"] * want["max_plies"])
            require(entry["sha256"] == digest(data) and entry["metadata_sha256"] == digest(meta),
                    f"checksum mismatch for {stem}")
            validate_chunk(plan, i, json.loads(meta), data)
            for suffix, payload in [(".bin", data), (".json", meta)]:
                with (dest / (stem + suffix)).open("xb") as stream:
                    stream.write(payload)
        require(sorted(z.namelist()) == sorted(expected_names), "unexpected or duplicate archive members")
        return receipt

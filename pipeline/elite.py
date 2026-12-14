"""Preview Lichess Elite ZIPs. --apply builds a separate, immutable PGN pool."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from run_layout import ENGINE_BIN, chunk_manifest, read_json, write_json_atomic
from shards import require


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprints(paths):
    return [{"name": p.name, "sha256": sha(p), "metadata_sha256": sha(p.with_suffix(".json"))}
            for p in paths]


def corpus(directory):
    chunks = chunk_manifest(directory)
    paths = [directory / c["name"] for c in chunks]
    require(set(paths) == set(directory.glob("*.bin")), f"unexpected binary in {directory}")
    return paths, sum(c["samples"] for c in chunks)


def members(folder):
    require(folder.is_dir(), f"missing ZIP folder: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".zip"
                   and not p.name.startswith("."))
    require(paths, f"no ZIPs found directly inside {folder}")
    for path in paths:
        with zipfile.ZipFile(path) as z:
            valid = [m for m in z.infolist() if m.filename.lower().endswith(".pgn")
                     and not any(s.startswith(".") or s == "__MACOSX" for s in Path(m.filename).parts)]
            require(valid, f"{path.name}: no PGN members")
            for member in valid:
                require(member.file_size and not member.flag_bits & 1,
                        f"{path.name}: empty or encrypted PGN")
                with z.open(member) as stream:
                    head = stream.read(4096).removeprefix(b"\xef\xbb\xbf").lstrip()
                    require(head.startswith(b"["), f"{path.name}: expected PGN headers")
                    header = head.replace(b"\r\n", b"\n").split(b"\n\n", 1)[0]
                    missing = [k for k in ("WhiteElo", "BlackElo", "TimeControl")
                               if f"[{k} ".encode() not in header]
                    if missing:
                        print(f"Warning: {path.name}/{member.filename} first header lacks "
                              f"{', '.join(missing)}. Games missing these fields are excluded.")
                yield path, member


def stream(engine, plan, inputs):
    # The converter consumes one size-limited PGN at a time. Never extract ZIP paths.
    with tempfile.TemporaryFile() as summary:
        with subprocess.Popen([engine, "elite-pgn", plan], stdin=subprocess.PIPE, stdout=summary) as proc:
            try:
                with proc.stdin as dest:
                    for path, member in inputs:
                        print("Reading", path.name, member.filename, flush=True)
                        with zipfile.ZipFile(path) as archive, archive.open(member) as src:
                            shutil.copyfileobj(src, dest, 1024 * 1024)
            except BrokenPipeError as error:
                status = proc.wait()
                raise ValueError(f"converter stopped (exit {status}), see engine error above") from error
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise ValueError("Elite conversion failed")
        summary.seek(0)
        return json.load(summary)


def build(args):
    run, folder, out = args.run.resolve(), args.zips.resolve(), args.out.resolve()
    require(not out.is_relative_to(run) and not out.is_relative_to(folder),
            "place the output outside the run and the ZIP folder")
    require(not args.out.is_symlink() and not out.exists(), f"choose a new output directory: {out}")
    train, count = corpus(run / "supervised")
    val, _ = corpus(run / "supervised_val")
    inputs = list(members(folder))
    for path, member in inputs:
        print(f"{path.name}: {member.filename} ({member.file_size / 1e6:.1f} MB uncompressed)")
    extra = args.target - count
    require(extra > 0 and min(args.min_elo, args.min_seconds, args.test_games) >= 0, "invalid limits")
    print(f"Original {count:,} + target {extra:,} extra training positions "
          f"({extra*492/1e9:.2f} GB extra before test data and metadata).")
    print(f"Both Elo >= {args.min_elo}, base + 40 increments >= {args.min_seconds}s, "
          f"reserve {args.test_games} separate test games.")
    if not args.apply:
        print("Preview only. Checked ZIP headers, no games converted or files changed.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(out.parent).free >= extra * 492 + 1024**3,
            "insufficient free space for new positions and 1 GiB margin")
    with tempfile.TemporaryDirectory(prefix=".elite-", dir=out.parent) as tmp:
        stage = Path(tmp) / "pool"
        stage.mkdir()
        plan = dict(base=[[str(p) for p in paths] for paths in (train, val)],
                    extra=extra, min_elo=args.min_elo, min_seconds=args.min_seconds,
                    holdout_games=args.test_games, sizes=[m.file_size for _, m in inputs])
        write_json_atomic(stage / "plan.json", plan)
        archives = {p.name: sha(p) for p in dict.fromkeys(p for p, _ in inputs)}
        result = stream(args.engine.resolve(), stage / "plan.json", inputs)
        require(result["added"] > 0, "no new eligible games after filtering and deduplication")
        paths, added = corpus(stage / "extra")
        require(added == result["added"], "inconsistent output count")
        test = corpus(stage / "test")[0] if result["test_games"] else []
        manifest = dict(format="chessbot-elite-v1", source="Lichess Elite", license=args.license,
                        archives=archives, target=args.target, total=count + added,
                        plan=plan, base=fingerprints(train), validation=fingerprints(val),
                        extra=fingerprints(paths), test=fingerprints(test), **result)
        for row, (p, m) in zip(result["members"], inputs, strict=True):
            row.update(archive=p.name, member=m.filename)
        write_json_atomic(stage / "manifest.json", manifest)
        require(not out.exists(), "output appeared during conversion")
        stage.rename(out)
    print(f"Saved {added:,} new samples, {count+added:,} total, {result['test_games']} test games. "
          f"Manifest: {out / 'manifest.json'}")
    if added < extra:
        print("BELOW TARGET. Candidate D will report the actual pool size.")


def verified_extra(pool, base_hashes, val_hashes):
    meta = read_json(pool / "manifest.json")
    require(meta["format"] == "chessbot-elite-v1" and meta["base"] == base_hashes
            and meta["validation"] == val_hashes, "different original or validation pool")
    extra, count = corpus(pool / "extra")
    require(meta["added"] == count and meta["extra"] == fingerprints(extra),
            "extra training data changed")
    return extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "zips", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--engine", type=Path, default=ENGINE_BIN)
    p.add_argument("--target", type=int, default=16_000_000, help="total human training positions")
    p.add_argument("--test-games", type=int, default=1000)
    p.add_argument("--min-elo", type=int, default=2200)
    p.add_argument("--min-seconds", type=int, default=180)
    p.add_argument("--license", default="unspecified")
    p.add_argument("--apply", action="store_true")
    try:
        build(p.parse_args())
    except (ValueError, OSError, zipfile.BadZipFile, NotImplementedError) as error:
        sys.exit(f"elite: {error}")


if __name__ == "__main__":
    main()

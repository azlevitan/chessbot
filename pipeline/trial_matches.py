"""Offline screening and fixed-budget confirmation, separate from promotion."""
from pathlib import Path
import subprocess
import tempfile
import time

import candidates
import elo
import paired
import pairing
import racing
from run_layout import ENGINE_DIR, read_json, write_json_atomic
from shards import canonical, digest, require
from stage_support import flags
from stages import _inference

BOOK = ENGINE_DIR / "data/benchmark.txt"


def screen(engine, work, plan, match, games, *, diagnostic=None, results=None):
    a, b = match
    book = BOOK.read_bytes()
    require(book != pairing.BOOK and 2 <= games <= len(book.splitlines())*2 and games % 2 == 0,
            "choose an even game count within the separate benchmark book")
    cfg = plan["config"]
    settings = cfg["match"]
    if diagnostic is None:
        results = work
        models = [str(work/name/"model.onnx") for name in match]
        hashes = [candidates.checked(work, plan, name)["files"]["model.onnx"] for name in match]
    else:
        models = [str(diagnostic[name][0]) for name in match]
        hashes = [diagnostic[name][1] for name in match]
    seed = plan["generation"] * 1_000_000 + 500_000
    output = results / f"{match}-{games}.json"
    if output.exists():
        record = read_json(output)
        require(record["models"] == hashes, "screened candidates changed")
    else:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            result = Path(tmp) / "match.json"
            started = time.monotonic()
            subprocess.run([engine, "match", "--a", models[0], "--b", models[1], "--out", result,
                            "--openings", BOOK, "--games", str(games), "--seed", str(seed),
                            *flags(settings, ("sims", "batch", "max_plies")),
                            *flags(_inference(cfg), ("ep", "threads", "infer_batch"))], check=True)
            record = dict(models=hashes, match=read_json(result), seconds=time.monotonic()-started)
    if diagnostic is not None:
        record["diagnostic_only"] = True
    scores = pairing.validate(record["match"], games=games, offset=0, seed=seed,
                              max_plies=settings["max_plies"], a=models[0], b=models[1],
                              sims=settings["sims"], batch=settings["batch"], book=book)
    score = sum(scores)/(2*games)
    record.update(score=score, elo=elo.score_to_elo(score, games), elo_ci95=list(paired.elo_ci95(scores)),
                  pair_counts=paired.histogram(scores))
    if not output.exists():
        write_json_atomic(output, record)
    print(f"{a} vs {b}: {score:.1%}, {record['elo']:+.1f} Elo, 95% CI {record['elo_ci95']}. "
          "Screen only. No promotion decision.")


def race(engine, work, plan, control, names, *, block_pairs, max_pairs, confidence, control_first=True):
    """Successive elimination against one control on the benchmark book (screen only)."""
    require(control not in names, "control cannot challenge itself")
    for name in (control, *names):
        require(name in plan["trials"], f"candidate {name} unavailable in this plan")
    book = BOOK.read_bytes()
    seed = plan["generation"] * 1_000_000 + 600_000
    folder = work / "race"
    if engine is not None:
        folder.mkdir(exist_ok=True)
    hashes = {name: candidates.checked(work, plan, name)["files"]["model.onnx"] for name in (control, *names)}

    def play_block(name, offset, pairs):
        key = name + control if len(name) == len(control) == 1 else f"{name}.{control}"
        output = folder / f"{key}-{offset:03d}-{pairs:03d}.json"
        scores, _ = match_block(engine, work, plan, name, control, [hashes[name], hashes[control]],
                                output, BOOK, book, seed, offset, pairs)
        return scores

    report = racing.race(play_block, list(names), block_pairs=block_pairs, max_pairs=max_pairs,
                         book_pairs=len(book.splitlines()), confidence=confidence, control_first=control_first)
    report.update(control=control, seed=seed)
    for name in (control, *names):
        drift = read_json(work/name/"train.json").get("value_drift", {})
        if drift.get("alarm"):
            print(f"WARNING: {name} flagged value-head drift: {drift}", flush=True)
            report.setdefault("drift_alarms", []).append(name)
    winner = control if report["winner"] == racing.CONTROL else report["winner"]
    if engine is None:
        return dict(report, recommended=winner)
    if all(len(n) == 1 for n in (control, *names)):
        write_json_atomic(folder / f"race-{control}-{''.join(names)}.json", report)
    report["recommended"] = winner
    write_json_atomic(work / "race.json", report)
    print(f"Race after {report['pairs']} pairs each: {winner} "
          f"({'decided' if report['decided'] else 'budget reached, earliest survivor'}). "
          "Screen only. No promotion decision.", flush=True)
    return report


CONFIRMATION = ENGINE_DIR / "data/confirmation.txt"
BOOK_HASH = "ca247f338de05f348930aaa47def8b83c88d10cb3202cf37384bfacadce90e5d"


def match_block(engine, work, plan, name, control, hashes, output, path, book, seed, offset, pairs):
    """Play a whole block or revalidate a saved block. None means strictly read-only."""
    cfg = plan["config"]
    settings = cfg["match"]
    a, b = (str(work / label / "model.onnx") for label in (name, control))
    if output.exists():
        record = read_json(output)
        require(record["models"] == hashes and record["sha256"] == digest(canonical(record["match"])),
                "candidates or cached match changed")
    else:
        require(engine is not None, f"missing match block {output}")
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            result = Path(tmp) / "match.json"
            started = time.monotonic()
            subprocess.run([engine, "match", "--a", a, "--b", b, "--out", result,
                            "--openings", path, "--games", str(2 * pairs), "--seed", str(seed),
                            "--opening-offset", str(offset),
                            *flags(settings, ("sims", "batch", "max_plies")),
                            *flags(_inference(cfg), ("ep", "threads", "infer_batch"))], check=True)
            record = dict(models=hashes, match=read_json(result), seconds=time.monotonic()-started)
            record["sha256"] = digest(canonical(record["match"]))
    scores = pairing.validate(record["match"], games=2 * pairs, offset=offset, seed=seed,
                              max_plies=settings["max_plies"], a=a, b=b,
                              sims=settings["sims"], batch=settings["batch"], book=book)
    if engine is not None:
        if not output.exists():
            write_json_atomic(output, record)
        print(f"{name} vs {control}, openings {offset}-{offset + pairs - 1}: "
              f"{sum(scores) / (4 * pairs):.1%}", flush=True)
    return scores, record["match"]


def confirm(engine, work, plan, name, control, games, block_games, opening_offset=0):
    """Freeze the schedule before play. Always use every pair, even after a decisive block."""
    book = CONFIRMATION.read_bytes()
    require(digest(book) == BOOK_HASH and len(book.splitlines()) == 200, "confirmation book changed")
    require(name != control and "confirmation" not in {n.casefold() for n in plan["trials"]},
            "choose a distinct challenger and control without a confirmation directory conflict")
    require(all(type(n) is int and n >= 2 and n % 2 == 0 for n in (games, block_games))
            and type(opening_offset) is int and 0 <= opening_offset <= 200 - games // 2,
            "use even positive game and block counts within 200 confirmation pairs")
    hashes = [candidates.checked(work, plan, n)["files"]["model.onnx"] for n in (name, control)]
    seed = plan["generation"] * 1_000_000 + 700_000
    folder = work / "confirmation" / f"{name}.{control}"
    manifest = folder / "schedule.json"
    schedule = dict(format="chessbot-confirmation-v1", plan=candidates.signature(plan),
                    candidate=name, control=control, models=hashes, book_sha256=BOOK_HASH,
                    seed=seed, games=games, block_games=block_games, opening_offset=opening_offset)
    if engine is not None:
        from elite import sha
        schedule["engine_sha256"] = sha(engine)
    else:
        schedule["engine_sha256"] = read_json(manifest)["engine_sha256"]
    if manifest.exists():
        require(read_json(manifest) == schedule, "confirmation schedule, engine or inputs changed")
    else:
        require(engine is not None and not list(folder.glob("block-*.json")), "missing confirmation schedule")
        write_json_atomic(manifest, schedule)
    scores = []
    counts = dict(wins=0, draws=0, losses=0)
    for played in range(0, games, block_games):
        offset = opening_offset + played // 2
        pairs = min(games - played, block_games) // 2
        output = folder / f"block-{offset:03d}.json"
        values, result = match_block(engine, work, plan, name, control, hashes, output,
                                     CONFIRMATION, book, seed, offset, pairs)
        scores.extend(values)
        for key, field in zip(counts, ("a_wins", "draws", "b_wins")):
            counts[key] += result[field]
    score = sum(scores) / (2 * games)
    report = dict(schedule, **counts, pairs=len(scores), score=score, pair_counts=paired.histogram(scores),
                  score_ci95=list(racing.score_interval(scores, .95)), elo=elo.score_to_elo(score, games),
                  elo_ci95=list(paired.elo_ci95(scores)))
    summary = folder / "summary.json"
    if engine is None or summary.exists():
        require(canonical(read_json(summary)) == canonical(report), "confirmation summary changed")
    else:
        write_json_atomic(summary, report)
    if engine is not None:
        print(f"{name} vs {control}, {games} games, {score:.1%}, {report['elo']:+.1f} Elo, "
              f"paired 95% CI {report['elo_ci95']}. No promotion decision.")
    return report


def saved_race(work, plan):
    report = read_json(work / "race.json")
    names = [n for n in report["order"] if n != racing.CONTROL]
    verified = race(None, work, plan, report["control"], names, block_pairs=report["block_pairs"],
                    max_pairs=report["max_pairs"], confidence=report["confidence"],
                    control_first=report["order"][0] == racing.CONTROL)
    require(canonical(verified) == canonical(report), "race summary changed")
    return report

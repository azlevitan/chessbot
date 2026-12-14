//! Stream length-delimited monthly PGNs from pipeline/elite.py into a fresh pool.
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use cozy_chess::Board;
use hmac_sha256::Hash;
use serde::Deserialize;
use serde_json::json;

use super::{convert_pgn::convert_game, pgn_output::PgnOutput};
use crate::encoder::sample::{TrainingSample, SAMPLE_BYTES};
use crate::encoder::tensor_encoder::encode_sample;
use crate::pgn::{PgnReader, RawGame};

#[derive(Deserialize)]
struct Plan {
    base: Vec<Vec<PathBuf>>,
    sizes: Vec<u64>,
    extra: u64,
    min_elo: u32,
    min_seconds: u32,
    holdout_games: u64,
}

type Seen = HashSet<[u8; 32]>;

// A game key is the complete sequence of canonical played moves. Ignore tags,
// annotations, player names and results, including conflicting outcome labels.
fn append_move(sample: &TrainingSample, moves: &mut Vec<u8>) -> Result<u16> {
    ensure!(
        (1..=64).contains(&{ sample.num_legal_moves }),
        "invalid policy size"
    );
    let policy = sample.policy;
    let mut played = None;
    for p in policy.iter().take(sample.num_legal_moves as usize) {
        if p.prob == 1.0 && played.is_none() && p.move_idx < 4168 {
            played = Some(p.move_idx);
        } else {
            ensure!(p.prob == 0.0, "expected one-hot human policy");
        }
    }
    let index = played.context("missing played move")?;
    moves.extend(index.to_le_bytes());
    Ok(index)
}

fn index_pool(paths: &[PathBuf], seen: &mut Seen) -> Result<()> {
    // Only a new standard game has the initial board AND a zero halfmove
    // clock. A knight shuffle back to the initial board keeps a nonzero clock.
    let start = encode_sample(&Board::default(), &[], 1, 0.);
    let mut moves = Vec::new();
    let (mut starts, mut games) = (0, 0);
    let mut board = Board::default();
    let mut buf = [0; SAMPLE_BYTES];
    for path in paths {
        let meta: serde_json::Value =
            serde_json::from_reader(File::open(path.with_extension("json"))?)?;
        games += meta["games"].as_u64().context("missing PGN game count")?;
        let mut input = BufReader::new(File::open(path)?);
        for _ in 0..meta["samples"].as_u64().context("missing sample count")? {
            input.read_exact(&mut buf)?;
            if buf[..99] == start.as_bytes()[..99] {
                if !moves.is_empty() {
                    seen.insert(Hash::hash(&moves));
                    moves.clear();
                }
                board = Board::default();
                starts += 1;
            }
            ensure!(starts > 0, "expected standard-start supervised games");
            // Check continuity even across file boundaries. A missing start
            // marker or an unexpected setup must never silently join games.
            let expected = encode_sample(&board, &[], 1, 0.);
            ensure!(
                buf[..99] == expected.as_bytes()[..99],
                "discontinuous original game {starts} in {}",
                path.display()
            );
            let index = append_move(&TrainingSample::from_bytes(&buf), &mut moves)?;
            let mv = crate::encoder::move_mapper::index_to_move(&board, index as usize)
                .context("illegal move in original game")?;
            board.play_unchecked(mv);
        }
    }
    ensure!(
        starts <= games && starts > 0,
        "cannot verify game boundaries in original PGNs ({starts} starts, {games} games)"
    );
    // PgnOutput counts finished games with zero moves, which emit no rows.
    if games > starts {
        eprintln!(
            "{}: replay verified {starts} nonempty games, {} additional game counts without starts",
            paths[0].display(),
            games - starts
        );
    }
    seen.insert(Hash::hash(&moves));
    Ok(())
}

fn rejected(g: &RawGame, plan: &Plan) -> Option<&'static str> {
    if !g.is_standard() || g.tag("FEN").is_some() || g.tag("SetUp") == Some("1") {
        return Some("variant_or_setup");
    }
    if g.sans.is_empty()
        || g.termination.is_none()
        || g.result().is_none()
        || g.tag("Result")
            .is_some_and(|r| Some(r) != g.termination.as_deref())
        || g.tag("Termination")
            .is_some_and(|t| !t.eq_ignore_ascii_case("normal"))
    {
        return Some("result_or_termination");
    }
    if ["WhiteTitle", "BlackTitle"]
        .iter()
        .any(|key| g.tag(key).is_some_and(|v| v.eq_ignore_ascii_case("BOT")))
    {
        return Some("bot");
    }
    if ["WhiteElo", "BlackElo"].iter().any(|key| {
        g.tag(key)
            .and_then(|v| v.parse::<u32>().ok())
            .is_none_or(|n| n < plan.min_elo)
    }) {
        return Some("rating");
    }
    let tc = g.tag("TimeControl").and_then(|v| {
        let (base, inc) = v.split_once('+').unwrap_or((v, "0"));
        base.parse::<u32>()
            .ok()?
            .checked_add(inc.parse::<u32>().ok()?.checked_mul(40)?)
    });
    let event = g.tag("Event").unwrap_or("").to_lowercase();
    if event.contains("bullet") || tc.is_none_or(|n| n < plan.min_seconds) {
        return Some("time_control");
    }
    None
}

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 1,
        "elite-pgn needs a plan from pipeline/elite.py"
    );
    let file = PathBuf::from(&args[0]);
    let plan: Plan = serde_json::from_reader(File::open(&file)?)?;
    ensure!(
        plan.base.len() == 2 && !plan.sizes.is_empty() && plan.extra > 0,
        "invalid plan"
    );
    let mut seen = Seen::new();
    for paths in &plan.base {
        index_pool(paths, &mut seen)?;
    }
    let writer = |name| -> Result<PgnOutput> {
        let out = file.with_file_name(name);
        fs::create_dir(&out)?;
        Ok(PgnOutput::new(out, Some(262144), "Lichess Elite".into(), 0))
    };
    let mut train = writer("extra")?;
    let mut holdout = writer("test")?;
    let mut stdin = io::stdin().lock();
    let (mut added, mut reserved, mut index) = (0u64, 0u64, 0u64);
    let mut stats = vec![];
    for (i, &size) in plan.sizes.iter().enumerate() {
        let left = (plan.sizes.len() - i) as u64;
        let target = added + plan.extra.saturating_sub(added).div_ceil(left);
        let reserve = reserved + (plan.holdout_games - reserved).div_ceil(left);
        let mut member = (&mut stdin).take(size);
        let mut reader = PgnReader::new(&mut member);
        let mut counts = BTreeMap::new();
        let before = added;
        let mut first_date: Option<String> = None;
        let mut last_date: Option<String> = None;
        while added < target || reserved < reserve {
            let Some(game) = reader.next_game()? else {
                break;
            };
            let current = index;
            index += 1;
            let reason = if let Some(reason) = rejected(&game, &plan) {
                reason
            } else if let Ok(samples) = convert_game(&game) {
                let mut moves = Vec::with_capacity(samples.len() * 2);
                for sample in &samples {
                    append_move(sample, &mut moves)?;
                }
                if !seen.insert(Hash::hash(&moves)) {
                    "duplicate"
                } else if reserved < reserve {
                    holdout.write_game(&samples, current)?;
                    reserved += 1;
                    "test"
                } else {
                    train.write_game(&samples, current)?;
                    if let Some(date) = game.tag("UTCDate").or_else(|| game.tag("Date")) {
                        if date.len() == 10 && !date.contains('?') {
                            if first_date.as_deref().is_none_or(|d| date < d) {
                                first_date = Some(date.to_owned());
                            }
                            if last_date.as_deref().is_none_or(|d| date > d) {
                                last_date = Some(date.to_owned());
                            }
                        }
                    }
                    added += samples.len() as u64;
                    "train"
                }
            } else {
                "illegal_moves"
            };
            *counts.entry(reason).or_insert(0u64) += 1;
        }
        // Drain to the next member boundary so ZIP CRC errors surface in Python.
        io::copy(&mut member, &mut io::sink())?;
        ensure!(member.limit() == 0, "truncated PGN stream");
        eprintln!(
            "Member {}: {:?}, {} training positions",
            i + 1,
            counts,
            added - before
        );
        stats.push(json!({"counts": counts, "added":added-before,
                          "first_train_date":first_date, "last_train_date":last_date}));
    }
    train.finish()?;
    holdout.finish()?;
    println!(
        "{}",
        json!({"members": stats, "added":added,"test_games":reserved})
    );
    Ok(())
}

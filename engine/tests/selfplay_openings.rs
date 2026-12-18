//! Training opening books and per-game sample counts in self-play sidecars.

use std::fs;

use engine::cli::selfplay::{generate, generate_with_book, parse_args};
use engine::encoder::sample::{TrainingSample, SAMPLE_BYTES};
use engine::nn::ort_infer::UniformEvaluator;
use engine::selfplay::openings::SelfPlayBook;
use engine::selfplay::SelfPlayConfig;
use serde_json::Value;

const BOOK: &str = include_str!("../data/selfplay_openings.txt");
/// Canonical start position: us = white pieces on ranks 1–2, them on 7–8.
const START: [u64; 12] = [
    0xFF00, 0x42, 0x24, 0x81, 0x08, 0x10,
    0x00FF_0000_0000_0000, 0x4200_0000_0000_0000, 0x2400_0000_0000_0000,
    0x8100_0000_0000_0000, 0x0800_0000_0000_0000, 0x1000_0000_0000_0000,
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("chessbot-book-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cfg() -> SelfPlayConfig {
    SelfPlayConfig { sims: 16, max_plies: 40, ..SelfPlayConfig::default() }
}

fn samples(path: &std::path::Path) -> Vec<TrainingSample> {
    fs::read(path).unwrap().chunks(SAMPLE_BYTES).map(TrainingSample::from_bytes).collect()
}

fn sidecar(path: &std::path::Path) -> Value {
    serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap()
}

fn starts(rows: &[TrainingSample], sizes: &[u64]) -> Vec<bool> {
    let mut offset = 0;
    sizes
        .iter()
        .map(|&n| {
            let first = rows[offset].bitboards;
            offset += n as usize;
            first == START
        })
        .collect()
}

#[test]
fn sidecar_lists_samples_per_game() {
    let dir = Scratch::new("sidecar");
    let out = dir.path().join("chunk_000000.bin");
    let n = generate(&mut UniformEvaluator, 3, 11, &cfg(), &out).unwrap();
    let meta = sidecar(&out);
    let sizes: Vec<u64> = meta["game_samples"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(sizes.len(), 3);
    assert_eq!(sizes.iter().sum::<u64>(), n);
    assert!(meta.get("opening_book").is_none());
    assert!(starts(&samples(&out), &sizes).iter().all(|&s| s), "standard games begin at the start");
}

#[test]
fn zero_fraction_book_keeps_moves_but_records_the_book() {
    let dir = Scratch::new("zero");
    let (plain, booked) = (dir.path().join("a.bin"), dir.path().join("b.bin"));
    generate(&mut UniformEvaluator, 2, 5, &cfg(), &plain).unwrap();
    let book = SelfPlayBook::from_text(BOOK, BOOK.as_bytes(), 0.0).unwrap();
    generate_with_book(&mut UniformEvaluator, 2, 5, &cfg(), &booked, &book).unwrap();
    // The second draw shifts later RNG use, so only the start positions are comparable.
    let meta = sidecar(&booked);
    assert_eq!(meta["opening_games"], 0);
    assert_eq!(meta["opening_fraction"], 0.0);
    assert_eq!(meta["opening_book"].as_str().unwrap().len(), 64);
    let sizes: Vec<u64> = meta["game_samples"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert!(starts(&samples(&booked), &sizes).iter().all(|&s| s));
}

#[test]
fn full_fraction_starts_every_game_from_the_book() {
    let dir = Scratch::new("full");
    let out = dir.path().join("chunk.bin");
    let book = SelfPlayBook::from_text(BOOK, BOOK.as_bytes(), 1.0).unwrap();
    let n = generate_with_book(&mut UniformEvaluator, 4, 21, &cfg(), &out, &book).unwrap();
    let meta = sidecar(&out);
    assert_eq!(meta["opening_games"], 4);
    let sizes: Vec<u64> = meta["game_samples"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(sizes.iter().sum::<u64>(), n);
    assert!(starts(&samples(&out), &sizes).iter().all(|&s| !s));
    // Same seed, same games.
    let again = dir.path().join("again.bin");
    generate_with_book(&mut UniformEvaluator, 4, 21, &cfg(), &again, &book).unwrap();
    assert_eq!(fs::read(&out).unwrap(), fs::read(&again).unwrap());
}

#[test]
fn cli_requires_book_and_fraction_together_and_rejects_match_books() {
    let dir = Scratch::new("cli");
    let base = ["--out", "x.bin", "--seed", "1"].map(String::from).to_vec();
    let with = |extra: &[&str]| {
        let mut args = base.clone();
        args.extend(extra.iter().map(|s| s.to_string()));
        parse_args(&args)
    };
    assert!(with(&["--opening-fraction", "0.2"]).is_err());
    let book = dir.path().join("book.txt");
    fs::write(&book, BOOK).unwrap();
    let path = book.to_str().unwrap();
    assert!(with(&["--opening-book", path]).is_err());
    assert!(with(&["--opening-book", path, "--opening-fraction", "0.2"]).unwrap().book.is_some());
    let promotion = dir.path().join("promotion.txt");
    fs::write(&promotion, include_str!("../data/openings.txt")).unwrap();
    let error = with(&["--opening-book", promotion.to_str().unwrap(), "--opening-fraction", "0.2"])
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("evaluation-book position"));
}

//! Training-only opening book for self-play "exploring starts".
//!
//! A book line is played without search, so its plies produce no samples.
//! Lines must not reach any position of any evaluation book: training
//! from match openings would contaminate promotion and screening results.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use cozy_chess::{Board, Move};

use crate::eval::openings::{parse_book, BOOK};

/// The separate screening book used by `pipeline/experiment.py`.
pub const BENCHMARK_BOOK: &str = include_str!("../../data/benchmark.txt");

const CONFIRMATION_BOOK: &str = include_str!("../../data/confirmation.txt");

pub struct SelfPlayBook {
    lines: Vec<Vec<Move>>,
    /// Lowercase hex SHA-256 of the book file's bytes.
    pub sha256: String,
    /// Probability that a game starts from a book line, as given on the CLI.
    pub fraction: f64,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn final_positions(lines: &[Vec<Move>]) -> Vec<Board> {
    lines
        .iter()
        .map(|line| {
            let mut board = Board::default();
            for &mv in line {
                board.play_unchecked(mv);
            }
            board
        })
        .collect()
}

impl SelfPlayBook {
    pub fn load(path: &Path, fraction: f64) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading opening book {}", path.display()))?;
        let text = std::str::from_utf8(&bytes).context("opening book must be UTF-8")?;
        Self::from_text(text, &bytes, fraction)
    }

    pub fn from_text(text: &str, bytes: &[u8], fraction: f64) -> Result<Self> {
        ensure!(
            fraction.is_finite() && (0.0..=1.0).contains(&fraction),
            "--opening-fraction must be between 0 and 1"
        );
        let lines = parse_book(text).context("invalid self-play opening book")?;
        let reserved: Vec<Board> = [BOOK, BENCHMARK_BOOK, CONFIRMATION_BOOK]
            .into_iter()
            .flat_map(|book| final_positions(&parse_book(book).expect("embedded book is valid")))
            .collect();
        for (index, line) in lines.iter().enumerate() {
            // Reject a line passing through, not only ending at, a match opening.
            let mut board = Board::default();
            for &mv in line {
                board.play_unchecked(mv);
                ensure!(
                    !reserved.iter().any(|other| board.same_position(other)),
                    "self-play opening line {} reaches an evaluation-book position",
                    index + 1
                );
            }
            ensure!(
                board.status() == cozy_chess::GameStatus::Ongoing,
                "self-play opening line {} ends the game",
                index + 1
            );
        }
        Ok(Self {
            lines,
            sha256: hex(&hmac_sha256::Hash::hash(bytes)),
            fraction,
        })
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn line(&self, index: usize) -> &[Move] {
        &self.lines[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_books_are_rejected_for_training() {
        let error = SelfPlayBook::from_text(BOOK, BOOK.as_bytes(), 0.5)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("evaluation-book position"));
        let error = SelfPlayBook::from_text(BENCHMARK_BOOK, BENCHMARK_BOOK.as_bytes(), 0.5)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("evaluation-book position"));
    }

    #[test]
    fn confirmation_positions_are_distinct_and_reserved() {
        let combined = format!("{BOOK}{BENCHMARK_BOOK}{CONFIRMATION_BOOK}");
        assert_eq!(parse_book(&combined).unwrap().len(), 800);
        let games = parse_book(CONFIRMATION_BOOK).unwrap();
        for board in final_positions(&games) {
            assert_eq!(board.status(), cozy_chess::GameStatus::Ongoing);
            assert!(board.checkers().is_empty());
        }
        assert!(
            SelfPlayBook::from_text(CONFIRMATION_BOOK, CONFIRMATION_BOOK.as_bytes(), 1.0).is_err()
        );
    }

    #[test]
    fn bundled_selfplay_book_is_disjoint_and_hashed() {
        let text = include_str!("../../data/selfplay_openings.txt");
        let book = SelfPlayBook::from_text(text, text.as_bytes(), 0.2).unwrap();
        assert!(book.len() >= 500);
        assert_eq!(book.sha256.len(), 64);
        assert!(SelfPlayBook::from_text(text, text.as_bytes(), 1.5).is_err());
    }
}

//! Embedded, legality-checked opening sequences for paired evaluation games.

use std::collections::HashMap;

use anyhow::{ensure, Context, Result};
use cozy_chess::{Board, Move};

use crate::uci::notation::move_from_uci;

pub const BOOK: &str = include_str!("../../data/openings.txt");

/// Stable across Rust/Python versions, independent of player RNGs and block sizes.
pub fn opening_order(seed: u64, size: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..size).collect();
    order.sort_by_cached_key(|i| hmac_sha256::Hash::hash(format!("{seed}:{i}").as_bytes()));
    order
}

/// Distinct positions after 2–8 plies from the start position.
/// A malformed embedded book is a source-asset error and fails with context.
pub fn openings() -> Vec<Vec<Move>> {
    parse_book(BOOK).expect("invalid embedded engine/data/openings.txt")
}

/// Parse an external book using the same format and legality checks as the embedded one.
pub fn parse_book(text: &str) -> Result<Vec<Vec<Move>>> {
    let lines: Vec<_> = text.lines().collect();
    ensure!(
        lines.len() >= 50,
        "opening book must contain at least 50 lines"
    );
    let mut seen: HashMap<u64, Vec<Board>> = HashMap::new();
    lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let number = index + 1;
            let tokens: Vec<_> = line.split_whitespace().collect();
            ensure!(
                (2..=8).contains(&tokens.len()),
                "opening line {number} must contain 2–8 plies"
            );
            let mut board = Board::default();
            let moves = tokens
                .into_iter()
                .enumerate()
                .map(|(ply, token)| {
                    let mv = move_from_uci(&board, token).with_context(|| {
                        format!("opening line {number}, ply {}: {token}", ply + 1)
                    })?;
                    board.play_unchecked(mv);
                    Ok(mv)
                })
                .collect::<Result<Vec<_>>>()?;
            // Ignore clocks and irrelevant en passant targets, retain castling rights.
            let bucket = seen.entry(board.hash_without_ep()).or_default();
            ensure!(
                !bucket.iter().any(|other| board.same_position(other)),
                "duplicate opening position at line {number}"
            );
            bucket.push(board);
            Ok(moves)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn book_contains_legal_castling_in_standard_uci_form() {
        let book = openings();
        let mut has_castling = false;
        for opening in book {
            let mut board = Board::default();
            for mv in opening {
                assert!(board.is_legal(mv));
                has_castling |= board.color_on(mv.to) == Some(board.side_to_move());
                board.play_unchecked(mv);
            }
        }
        assert!(has_castling);
    }

    #[test]
    fn books_are_disjoint_and_transpositions_are_rejected() {
        let holdout = include_str!("../../data/benchmark.txt");
        let books = parse_book(&format!("{BOOK}{holdout}")).unwrap();
        assert_eq!(books.len(), 600);
        for moves in books {
            let mut board = Board::default();
            for mv in moves { board.play(mv); }
            assert_eq!(board.status(), cozy_chess::GameStatus::Ongoing);
        }
        let transposition = "g1f3 g8f6 d2d4 d7d5\nd2d4 d7d5 g1f3 g8f6\n";
        assert!(parse_book(&format!("{transposition}{BOOK}"))
            .unwrap_err().to_string().contains("duplicate opening position at line 2"));
    }

    #[test]
    fn invalid_assets_report_count_duplicates_lengths_and_illegal_moves() {
        assert!(parse_book("e2e4 e7e5\n").is_err());
        let duplicate = "e2e4 e7e5\n".repeat(50);
        assert!(parse_book(&duplicate)
            .unwrap_err()
            .to_string()
            .contains("duplicate"));
        for replacement in ["e2e4", "e2e5 e7e5"] {
            let mut lines: Vec<_> = BOOK.lines().collect();
            lines[0] = replacement;
            assert!(parse_book(&lines.join("\n")).is_err());
        }
    }
}

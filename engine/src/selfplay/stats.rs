//! Self-play result, termination, and resignation-audit counters.

use serde::Serialize;
use serde_json::{json, Value};

use super::openings::SelfPlayBook;
use super::{GameRecord, SelfPlayConfig, Termination};
use crate::cli::bin_writer::GameResult;

#[derive(Default, Serialize)]
pub struct Results {
    white: u64,
    black: u64,
    draw: u64,
}

#[derive(Default, Serialize)]
pub struct Terminations {
    checkmate: u64,
    resign: u64,
    rule_draw: u64,
    repetition: u64,
    insufficient_material: u64,
    ply_cap: u64,
}

#[derive(Default)]
pub struct SelfPlayStats {
    games: u64,
    results: Results,
    terminations: Terminations,
    playthrough_games: u64,
    false_positives: u64,
    /// Samples written per game, in game order (one per searched ply).
    game_samples: Vec<u64>,
    book_games: u64,
}

impl SelfPlayStats {
    pub fn record(&mut self, game: &GameRecord) {
        self.games += 1;
        self.game_samples.push(game.plies.len() as u64);
        self.book_games += u64::from(game.from_book);
        if game.playthrough {
            self.playthrough_games += 1;
            if let Some(side) = game.would_resign {
                if game.result != GameResult::win_for(!side) {
                    self.false_positives += 1;
                }
            }
        }
        match game.result {
            GameResult::WhiteWins => self.results.white += 1,
            GameResult::BlackWins => self.results.black += 1,
            GameResult::Draw => self.results.draw += 1,
        }
        match game.termination {
            Termination::Checkmate => self.terminations.checkmate += 1,
            Termination::Resign => self.terminations.resign += 1,
            Termination::RuleDraw => self.terminations.rule_draw += 1,
            Termination::Repetition => self.terminations.repetition += 1,
            Termination::InsufficientMaterial => self.terminations.insufficient_material += 1,
            Termination::PlyCap => self.terminations.ply_cap += 1,
        }
    }

    /// Sidecar with the training-book fields when `book` was used.
    pub fn sidecar_with_book(
        &self, model: &str, seed: u64, cfg: &SelfPlayConfig, book: Option<&SelfPlayBook>,
    ) -> Value {
        let mut value = self.sidecar(model, seed, cfg);
        if let Some(book) = book {
            let object = value.as_object_mut().expect("sidecar is an object");
            object.insert("opening_book".into(), book.sha256.clone().into());
            object.insert("opening_fraction".into(), book.fraction.into());
            object.insert("opening_games".into(), self.book_games.into());
        }
        value
    }

    pub fn sidecar(&self, model: &str, seed: u64, cfg: &SelfPlayConfig) -> Value {
        json!({
            "game_samples": self.game_samples,
            "kind": "selfplay", "games": self.games, "model": model,
            "seed": seed, "sims": cfg.sims, "max_plies": cfg.max_plies,
            "temp_plies": cfg.temp_plies, "results": self.results,
            "terminations": self.terminations,
            "resign": { "threshold": cfg.resign_threshold, "consecutive": cfg.resign_consecutive,
                        "playthrough_games": self.playthrough_games,
                        "false_positives": self.false_positives }
        })
    }
}

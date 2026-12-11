//! Count what a Stockfish binpack holds and what the training filter keeps.
//! One thread per file. Copy to third_party/bullet/examples/nsce_binpack_stats.rs.
//!
//!   cargo r -r --example nsce_binpack_stats -- a.binpack b.binpack
//!
//! Prints one JSON object per file: entries, entries the trainers' filter
//! keeps, those split by the eight piece-count buckets, and by game result.

use bullet_lib::value::loader::sfbinpack::{Color, MoveType, PieceType, TrainingDataEntry};
use sfbinpack::{ChunkReader, read_chunk_into};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    thread,
};

fn filter_clean(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 2500
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
        && !(entry.pos.occupied().count() <= 4 && entry.score.unsigned_abs() < 20)
        && !(entry.score == 0 && entry.result == 0 && entry.ply >= 80)
        && !(entry.score >= 500 && entry.result < 0)
        && !(entry.score <= -500 && entry.result > 0)
}

fn entry_to_fen(entry: &TrainingDataEntry) -> String {
    let mut board = [b'.'; 64];
    let specs = [
        (Color::White, PieceType::Pawn, b'P'),
        (Color::White, PieceType::Knight, b'N'),
        (Color::White, PieceType::Bishop, b'B'),
        (Color::White, PieceType::Rook, b'R'),
        (Color::White, PieceType::Queen, b'Q'),
        (Color::White, PieceType::King, b'K'),
        (Color::Black, PieceType::Pawn, b'p'),
        (Color::Black, PieceType::Knight, b'n'),
        (Color::Black, PieceType::Bishop, b'b'),
        (Color::Black, PieceType::Rook, b'r'),
        (Color::Black, PieceType::Queen, b'q'),
        (Color::Black, PieceType::King, b'k'),
    ];
    for (c, pt, ch) in specs {
        let mut bb = entry.pos.pieces_bb_color(c, pt).bits();
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            board[sq] = ch;
            bb &= bb - 1;
        }
    }
    let mut fen = String::with_capacity(72);
    for rank in (0..8).rev() {
        let mut empty = 0u8;
        for file in 0..8 {
            let ch = board[rank * 8 + file];
            if ch == b'.' {
                empty += 1;
            } else {
                if empty > 0 {
                    fen.push((b'0' + empty) as char);
                    empty = 0;
                }
                fen.push(ch as char);
            }
        }
        if empty > 0 {
            fen.push((b'0' + empty) as char);
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    let stm = if entry.pos.side_to_move() == Color::White { 'w' } else { 'b' };
    fen.push_str(&format!(" {stm} - - 0 1"));
    fen
}

fn dump_val(path: &str, out_path: &str, count: usize, stride: usize) {
    let mut reader = BufReader::with_capacity(1 << 22, File::open(path).expect("open binpack"));
    let mut out = BufWriter::new(File::create(out_path).expect("create val jsonl"));
    let mut chunk = Vec::new();
    let mut kept = 0usize;
    let mut written = 0usize;
    while written < count && read_chunk_into(&mut reader, &mut chunk).unwrap() {
        let mut entries = ChunkReader::default();
        while written < count && entries.has_next(&chunk) {
            let entry = entries.next(&chunk);
            if !filter_clean(&entry) {
                continue;
            }
            kept += 1;
            if kept % stride != 0 {
                continue;
            }
            let fen = entry_to_fen(&entry);
            let wdl = f32::from(1 + entry.result) / 2.0;
            writeln!(
                out,
                "{{\"fen\":\"{fen}\",\"score\":{},\"wdl\":{wdl:.1},\"ply\":{}}}",
                entry.score, entry.ply
            )
            .unwrap();
            written += 1;
        }
    }
    out.flush().unwrap();
    eprintln!("wrote {written} validation positions from {path} to {out_path} (scanned {kept} clean entries)");
}

// Keep in step with bullet_nsce_simple_binpack.rs and bullet_nsce_hl_binpack.rs.
fn filter(entry: &TrainingDataEntry) -> bool {
    filter_clean(entry)
}

#[derive(Default)]
struct Stats {
    entries: u64,
    kept: u64,
    buckets: [u64; 8],
    results: [u64; 3],
    abs_score_sum: u64,
}

fn scan(path: &str) -> Stats {
    let mut reader = BufReader::with_capacity(1 << 22, File::open(path).unwrap_or_else(|err| {
        eprintln!("cannot open {path}: {err}");
        std::process::exit(1);
    }));
    let mut stats = Stats::default();
    let mut chunk = Vec::new();
    while read_chunk_into(&mut reader, &mut chunk).unwrap() {
        let mut entries = ChunkReader::default();
        while entries.has_next(&chunk) {
            let entry = entries.next(&chunk);
            stats.entries += 1;
            if !filter(&entry) {
                continue;
            }
            stats.kept += 1;
            let pieces = entry.pos.occupied().count() as usize;
            stats.buckets[(pieces.clamp(2, 32) - 2) / 4] += 1;
            stats.results[(entry.result + 1) as usize] += 1;
            stats.abs_score_sum += u64::from(entry.score.unsigned_abs());
        }
    }
    stats
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--dump-val") {
        if args.len() != 5 {
            eprintln!("usage: nsce_binpack_stats --dump-val <in.binpack> <out.jsonl> <count> <stride>");
            std::process::exit(2);
        }
        let count: usize = args[3].parse().expect("count");
        let stride: usize = args[4].parse().expect("stride");
        dump_val(&args[1], &args[2], count, stride);
        return;
    }
    let paths = args;
    if paths.is_empty() {
        eprintln!("usage: nsce_binpack_stats <file.binpack>...");
        std::process::exit(1);
    }
    let handles: Vec<_> = paths.iter().cloned().map(|path| thread::spawn(move || (scan(&path), path))).collect();
    for handle in handles {
        let (s, path) = handle.join().unwrap();
        println!(
            "{{\"file\": \"{}\", \"entries\": {}, \"kept\": {}, \"kept_by_bucket\": {:?}, \"kept_loss_draw_win\": {:?}, \"kept_mean_abs_score\": {:.1}}}",
            path.rsplit('/').next().unwrap_or(&path),
            s.entries,
            s.kept,
            s.buckets,
            s.results,
            s.abs_score_sum as f64 / s.kept.max(1) as f64
        );
    }
}

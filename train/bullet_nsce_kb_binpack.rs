//! King-bucketed NSCEPER2 nets from Stockfish-format binpacks (NSCE_BINPACKS,
//! comma separated). Inputs are bullet's ChessBucketsMirrored: 768 features
//! per king bucket, the board mirrored when the perspective's king stands on
//! files e–h. A factoriser (one shared 768×FT block) is trained alongside the
//! buckets and merged into them when the net is saved.
//!
//!   NSCE_ARCH    layered (default): (768·B→FT)×2 pairwise CReLU → 16 SCReLU
//!                → 32 SCReLU → 1, eight material output buckets (v3).
//!                simple: (768·B→FT)×2 SCReLU → 1, eight output buckets (v2).
//!   NSCE_FT      accumulator width, a multiple of 64 up to 2048 (default 1536)
//!   NSCE_LAYOUT  kb1, kb4 (default), kb8, kb10 or kb16, see layout(). kb4 at
//!                FT 1536 is about 5.7 MB gzipped for the web board; kb10 is
//!                about 14 MB (experiments/20261210_per2_kb_engine).
//!
//! quantised.bin starts with a 56-byte header (magic NSCEQB01, arch, ft,
//! input buckets, output buckets, the 32-entry layout) so that
//! tools/pack_nsceper2.py packs exactly the shape that was trained.
//! Copy to third_party/bullet/examples/nsce_kb_binpack.rs.

use bullet_lib::{
    game::{
        inputs::{Chess768, SparseInputType, get_num_buckets},
        outputs::{MaterialCount, OutputBuckets},
    },
    nn::{
        Affine, InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::sfbinpack::{MoveType, PieceType, SfBinpackLoader, TrainingDataEntry},
    },
};
use bulletformat::ChessBoard;
use std::path::{Path, PathBuf};

const OUTPUT_BUCKETS_8: usize = 8;
const OUTPUT_BUCKETS_32: usize = 32;
const PP3_FEATURES: usize = 1536;
const PAWN_STRUCT_FEATURES: usize = 384;
const KING_SHIELD_FEATURES: usize = 144;
const V6_EXTRA_FEATURES: usize = PP3_FEATURES + PAWN_STRUCT_FEATURES + KING_SHIELD_FEATURES;
const L2: usize = 16;
const L2_V3_IN: usize = 30;
const L3: usize = 32;
const PSQT_SCALE: i16 = 128;

/// 32 LayerStacks: material(8) x has_queens(2) x pawns_high(2, >=10 pawns).
/// Matches per2_output_bucket() in engine/src/nnue_per2.cpp and tools/per2_ref.py.
#[derive(Clone, Copy, Default)]
struct LayerStacks32;

impl OutputBuckets<ChessBoard> for LayerStacks32 {
    const BUCKETS: usize = OUTPUT_BUCKETS_32;

    fn bucket(&self, pos: &ChessBoard) -> u8 {
        let occ = pos.occ().count_ones() as u8;
        let mat_b = (occ.clamp(2, 32) - 2) / 4;
        let mut has_q = 0u8;
        let mut n_pawns = 0u8;
        Chess768.map_features(pos, |stm, _| {
            let pt = (stm % 384) / 64;
            if pt == 0 {
                n_pawns += 1;
            } else if pt == 4 {
                has_q = 1;
            }
        });
        let pawns_hi = u8::from(n_pawns >= 10);
        mat_b * 4 + has_q * 2 + pawns_hi
    }
}

// Exact PP_3Wide feature tables matching engine/src/nnue_per2.cpp and tools/per2_ref.py.
const PP3_FWD_IDX: [[i8; 4]; 3] = [
    [-1, 1, 4, -1],
    [-1, 2, 5, 7],
    [0, 3, 6, -1],
];
const PP3_OPP_IDX: [[i8; 7]; 3] = [
    [-1, 1, 4, 7, 9, 12, -1],
    [0, 2, 5, -1, 10, 13, 15],
    [-1, 3, 6, 8, 11, 14, -1],
];

fn pp3_same_feat(base_off: usize, sq1: usize, sq2: usize) -> Option<usize> {
    let (a, b) = if sq1 < sq2 { (sq1, sq2) } else { (sq2, sq1) };
    let df = (b & 7) as i32 - (a & 7) as i32;
    let dr = (b >> 3) as i32 - (a >> 3) as i32;
    if !(-1..=1).contains(&df) || !(0..=3).contains(&dr) {
        return None;
    }
    let idx = PP3_FWD_IDX[(df + 1) as usize][dr as usize];
    if idx >= 0 { Some(base_off + (a - 8) * 8 + idx as usize) } else { None }
}

fn pp3_opp_feat(own_sq: usize, opp_sq: usize) -> Option<usize> {
    let df = (opp_sq & 7) as i32 - (own_sq & 7) as i32;
    let dr = (opp_sq >> 3) as i32 - (own_sq >> 3) as i32;
    if !(-1..=1).contains(&df) || !(-3..=3).contains(&dr) {
        return None;
    }
    let idx = PP3_OPP_IDX[(df + 1) as usize][(dr + 3) as usize];
    if idx >= 0 { Some(768 + (own_sq - 8) * 16 + idx as usize) } else { None }
}

#[derive(Clone, Copy, Debug)]
struct ChessBucketsMirroredPP3 {
    buckets: [usize; 64],
    num_buckets: usize,
    use_pp3: bool,
    use_psk: bool,
}

impl ChessBucketsMirroredPP3 {
    fn new(layout_32: [usize; 32], use_pp3: bool, use_psk: bool) -> Self {
        let num_buckets = get_num_buckets(&layout_32);
        let mut expanded = [0; 64];
        for (idx, elem) in expanded.iter_mut().enumerate() {
            *elem = layout_32[(idx / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][idx % 8]];
        }
        Self { buckets: expanded, num_buckets, use_pp3, use_psk }
    }
}

impl SparseInputType for ChessBucketsMirroredPP3 {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        768 * self.num_buckets
            + if self.use_psk {
                V6_EXTRA_FEATURES
            } else if self.use_pp3 {
                PP3_FEATURES
            } else {
                0
            }
    }

    fn max_active(&self) -> usize {
        if self.use_psk {
            160
        } else if self.use_pp3 {
            96
        } else {
            32
        }
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let get = |ksq: u8| (if ksq % 8 > 3 { 7usize } else { 0usize }, 768 * self.buckets[usize::from(ksq)]);
        let (stm_flip, stm_bucket) = get(pos.our_ksq());
        let (ntm_flip, ntm_bucket) = get(pos.opp_ksq());
        if !self.use_pp3 {
            Chess768.map_features(pos, |stm, ntm| f(stm_bucket + (stm ^ stm_flip), ntm_bucket + (ntm ^ ntm_flip)));
            return;
        }
        let mut own_pawns = [0usize; 16];
        let mut opp_pawns = [0usize; 16];
        let mut n_own = 0usize;
        let mut n_opp = 0usize;

        Chess768.map_features(pos, |stm, ntm| {
            if stm < 64 && n_own < 16 {
                own_pawns[n_own] = stm;
                n_own += 1;
            } else if (384..448).contains(&stm) && n_opp < 16 {
                opp_pawns[n_opp] = stm - 384;
                n_opp += 1;
            }
            f(stm_bucket + (stm ^ stm_flip), ntm_bucket + (ntm ^ ntm_flip));
        });

        let pp3_base = 768 * self.num_buckets;
        for i in 0..n_own {
            let a = own_pawns[i];
            for j in (i + 1)..n_own {
                let b = own_pawns[j];
                if let Some(sf) = pp3_same_feat(0, a ^ stm_flip, b ^ stm_flip) {
                    let nf = pp3_same_feat(384, (a ^ 56) ^ ntm_flip, (b ^ 56) ^ ntm_flip).unwrap();
                    f(pp3_base + sf, pp3_base + nf);
                }
            }
        }
        for i in 0..n_opp {
            let a = opp_pawns[i];
            for j in (i + 1)..n_opp {
                let b = opp_pawns[j];
                if let Some(sf) = pp3_same_feat(384, a ^ stm_flip, b ^ stm_flip) {
                    let nf = pp3_same_feat(0, (a ^ 56) ^ ntm_flip, (b ^ 56) ^ ntm_flip).unwrap();
                    f(pp3_base + sf, pp3_base + nf);
                }
            }
        }
        for i in 0..n_own {
            let a = own_pawns[i];
            for j in 0..n_opp {
                let b = opp_pawns[j];
                if let Some(sf) = pp3_opp_feat(a ^ stm_flip, b ^ stm_flip) {
                    let nf = pp3_opp_feat((b ^ 56) ^ ntm_flip, (a ^ 56) ^ ntm_flip).unwrap();
                    f(pp3_base + sf, pp3_base + nf);
                }
            }
        }
        if !self.use_psk {
            return;
        }
        // Phase 2.4: Explicit Pawn Structure (384) + Symmetric King Shield / Pawn Storm (144).
        const FILE_A: u64 = 0x0101_0101_0101_0101;
        let file_bb = |fl: usize| FILE_A << fl;
        let adj_files = |fl: usize| {
            (if fl > 0 { FILE_A << (fl - 1) } else { 0 }) | (if fl < 7 { FILE_A << (fl + 1) } else { 0 })
        };
        let ranks_above = |rk: usize| if rk < 7 { !0u64 << (8 * (rk + 1)) } else { 0 };
        let ranks_below = |rk: usize| if rk > 0 { (1u64 << (8 * rk)) - 1 } else { 0 };

        let mut s_own_bb = 0u64;
        let mut s_opp_bb = 0u64;
        let mut n_own_bb = 0u64;
        let mut n_opp_bb = 0u64;
        for &a in &own_pawns[..n_own] {
            s_own_bb |= 1u64 << (a ^ stm_flip);
            n_opp_bb |= 1u64 << ((a ^ 56) ^ ntm_flip);
        }
        for &b in &opp_pawns[..n_opp] {
            s_opp_bb |= 1u64 << (b ^ stm_flip);
            n_own_bb |= 1u64 << ((b ^ 56) ^ ntm_flip);
        }

        let ps_base = pp3_base + PP3_FEATURES;
        for &a in &own_pawns[..n_own] {
            let s = a ^ stm_flip;
            let ns = (a ^ 56) ^ ntm_flip;
            let fl = s & 7;
            let rk = s >> 3;
            let fbb = file_bb(fl);
            let adj = adj_files(fl);
            let s_idx = s - 8;
            let n_idx = ns - 8;
            if (s_opp_bb & (fbb | adj) & ranks_above(rk)) == 0 {
                f(ps_base + s_idx, ps_base + 192 + n_idx);
            }
            if (s_own_bb & adj) == 0 {
                f(ps_base + 48 + s_idx, ps_base + 240 + n_idx);
            }
            if (s_own_bb & fbb & !(1u64 << s)) != 0 {
                f(ps_base + 96 + s_idx, ps_base + 288 + n_idx);
            }
            if (s_own_bb & adj & ((0xFFu64 << (8 * rk)) | (0xFFu64 << (8 * (rk - 1))))) != 0 {
                f(ps_base + 144 + s_idx, ps_base + 336 + n_idx);
            }
        }
        for &b in &opp_pawns[..n_opp] {
            let s = b ^ stm_flip;
            let ns = (b ^ 56) ^ ntm_flip;
            let fl = s & 7;
            let rk = s >> 3;
            let fbb = file_bb(fl);
            let adj = adj_files(fl);
            let s_idx = s - 8;
            let n_idx = ns - 8;
            if (s_own_bb & (fbb | adj) & ranks_below(rk)) == 0 {
                f(ps_base + 192 + s_idx, ps_base + n_idx);
            }
            if (s_opp_bb & adj) == 0 {
                f(ps_base + 240 + s_idx, ps_base + 48 + n_idx);
            }
            if (s_opp_bb & fbb & !(1u64 << s)) != 0 {
                f(ps_base + 288 + s_idx, ps_base + 96 + n_idx);
            }
            if (s_opp_bb & adj & ((0xFFu64 << (8 * rk)) | (0xFFu64 << (8 * (rk + 1))))) != 0 {
                f(ps_base + 336 + s_idx, ps_base + 144 + n_idx);
            }
        }

        let ks_base = ps_base + PAWN_STRUCT_FEATURES;
        let sides = [
            (usize::from(pos.our_ksq()) ^ stm_flip, s_own_bb, s_opp_bb, 0usize, 72usize),
            (usize::from(pos.opp_ksq()) ^ ntm_flip, n_own_bb, n_opp_bb, 72usize, 0usize),
        ];
        for (k_rel, own_bb, opp_bb, stm_off, ntm_off) in sides {
            let kf = k_rel & 7;
            let kr = k_rel >> 3;
            if kr <= 2 && kf <= 3 {
                for df in -1i32..=1 {
                    let fl = kf as i32 + df;
                    if !(0..=7).contains(&fl) {
                        continue;
                    }
                    for dr in 1usize..=3 {
                        let sq = (kr + dr) * 8 + fl as usize;
                        let slot = kf * 9 + (df + 1) as usize * 3 + (dr - 1);
                        if ((own_bb >> sq) & 1) != 0 {
                            f(ks_base + stm_off + slot, ks_base + ntm_off + slot);
                        }
                        if ((opp_bb >> sq) & 1) != 0 {
                            f(ks_base + stm_off + 36 + slot, ks_base + ntm_off + 36 + slot);
                        }
                    }
                }
            }
        }
    }

    fn shorthand(&self) -> String {
        if self.use_psk {
            format!("768x{}hm+pp3+psk", self.num_buckets)
        } else if self.use_pp3 {
            format!("768x{}hm+pp3", self.num_buckets)
        } else {
            format!("768x{}hm", self.num_buckets)
        }
    }

    fn description(&self) -> String {
        if self.use_psk {
            "King-bucketed mirrored HalfKA + PP_3Wide + PawnStruct + KingShield".to_string()
        } else if self.use_pp3 {
            "King-bucketed mirrored HalfKA + 1536 PP_3Wide pawn pairs".to_string()
        } else {
            "Horizontally mirrored, king bucketed psqt chess inputs".to_string()
        }
    }
}

/// Rank-major, files a–d (files e–h are mirrored onto them).
#[rustfmt::skip]
fn layout(name: &str) -> [usize; 32] {
    match name {
        "kb1" => [0; 32],
        "kb4" => [
            0, 0, 1, 1,
            2, 2, 2, 2,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
        ],
        "kb8" => [
            0, 1, 2, 3,
            4, 4, 5, 5,
            6, 6, 6, 6,
            6, 6, 6, 6,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
        ],
        // bullet examples/progression/4_multi_layer.rs
        "kb10" => [
            0, 1, 2, 3,
            4, 4, 5, 5,
            6, 6, 6, 6,
            7, 7, 7, 7,
            8, 8, 8, 8,
            8, 8, 8, 8,
            9, 9, 9, 9,
            9, 9, 9, 9,
        ],
        "kb16" => [
            0, 1, 2, 3,
            4, 5, 6, 7,
            8, 8, 9, 9,
            10, 10, 11, 11,
            12, 12, 13, 13,
            12, 12, 13, 13,
            14, 14, 15, 15,
            14, 14, 15, 15,
        ],
        _ => {
            eprintln!("NSCE_LAYOUT={name}: use kb1, kb4, kb8, kb10 or kb16");
            std::process::exit(1);
        }
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn file_sha256(path: &Path) -> String {
    let output = std::process::Command::new("sha256sum").arg(path).output().unwrap_or_else(|err| {
        eprintln!("sha256sum failed for {}: {err}", path.display());
        std::process::exit(1);
    });
    if !output.status.success() {
        eprintln!(
            "sha256sum {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        std::process::exit(1);
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let Some(hash) = text.split_whitespace().next() else {
        eprintln!("sha256sum produced no hash for {}", path.display());
        std::process::exit(1);
    };
    if hash.len() != 64 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
        eprintln!("sha256sum produced {hash:?} for {}", path.display());
        std::process::exit(1);
    }
    hash.to_string()
}

fn training_source_sha256() -> String {
    let configured = std::env::var("NSCE_GRAPH_SOURCE").unwrap_or_else(|_| "examples/nsce_kb_binpack.rs".to_string());
    let path = PathBuf::from(configured);
    if !path.is_file() {
        eprintln!(
            "training source {} is missing; set NSCE_GRAPH_SOURCE to the graph file that was compiled",
            path.display()
        );
        std::process::exit(1);
    }
    file_sha256(&path)
}

/// Identity of the training data: each binpack's name and size, plus its line
/// in a SHA256SUMS file next to it when there is one (tools/fetch_test80.sh
/// writes it). Hashing ~80 GB on every start would take minutes; the names,
/// sizes and recorded hashes catch a changed or reordered data set.
fn data_identity(paths: &[&str]) -> String {
    let mut text = String::new();
    for p in paths {
        let path = Path::new(p);
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or_else(|err| {
            eprintln!("cannot stat binpack {p}: {err}");
            std::process::exit(1);
        });
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let recorded = path
            .parent()
            .map(|d| d.join("SHA256SUMS"))
            .and_then(|sums| std::fs::read_to_string(sums).ok())
            .and_then(|sums| {
                sums.lines()
                    .find(|l| l.split_whitespace().nth(1) == Some(name.as_str()))
                    .and_then(|l| l.split_whitespace().next().map(str::to_string))
            })
            .unwrap_or_else(|| "-".to_string());
        text.push_str(&format!("{name}:{size}:{recorded};"));
    }
    // FNV-1a 64: a short, stable tag for graph_id (not a security hash).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{}x{h:016x}", paths.len())
}

fn ensure_graph_dir(dir: &Path, graph_id: &str) {
    let path = dir.join("graph_id");
    let accept_unmarked = std::env::var("NSCE_ACCEPT_UNMARKED").ok().as_deref() == Some("1");
    match std::fs::read_to_string(&path) {
        Ok(existing) => {
            let existing = existing.trim();
            if existing != graph_id {
                eprintln!(
                    "refusing to train in {}: graph_id is {existing:?}, this run is {graph_id:?}. Use a new NSCE_CHECKPOINT_DIR.",
                    dir.display()
                );
                std::process::exit(1);
            }
        }
        Err(_) => {
            if latest_checkpoint(dir).is_some() && !accept_unmarked {
                eprintln!(
                    "refusing to resume {}: checkpoints exist but graph_id is missing. Use a new NSCE_CHECKPOINT_DIR, or set NSCE_ACCEPT_UNMARKED=1 only after checking that these checkpoints were trained with this exact source.",
                    dir.display()
                );
                std::process::exit(1);
            }
            if let Err(err) = std::fs::write(&path, format!("{graph_id}\n")) {
                eprintln!("cannot write {}: {err}", path.display());
                std::process::exit(1);
            }
        }
    }
}

fn latest_checkpoint(dir: &Path) -> Option<(usize, PathBuf)> {
    let mut best: Option<(usize, PathBuf)> = None;
    let rd = std::fs::read_dir(dir).ok()?;
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
        let Some(num) = name.strip_prefix("nsce-") else { continue };
        let Ok(n) = num.parse::<usize>() else { continue };
        if !path.join("optimiser_state").exists() {
            continue;
        }
        if best.as_ref().map(|(m, _)| *m).unwrap_or(0) < n {
            best = Some((n, path));
        }
    }
    best
}

fn header(
    w0_bits: usize,
    arch: i32,
    ft: usize,
    in_buckets: usize,
    out_buckets: usize,
    layout: &[usize; 32],
    rank: usize,
) -> Vec<u8> {
    let magic: &[u8] = if arch == 5 {
        b"NSCEQB06"
    } else if arch == 4 {
        b"NSCEQB05"
    } else if arch == 3 {
        b"NSCEQB04"
    } else if arch == 2 {
        b"NSCEQB03"
    } else if w0_bits == 8 {
        b"NSCEQB02"
    } else {
        b"NSCEQB01"
    };
    let mut h = magic.to_vec();
    for v in [arch, ft as i32, in_buckets as i32, out_buckets as i32] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    h.extend(layout.iter().map(|&b| b as u8));
    if arch == 3 {
        h.extend_from_slice(&(rank as i32).to_le_bytes());
    }
    h
}

fn main() {
    let out_buckets = env_usize("NSCE_OUT_BUCKETS", OUTPUT_BUCKETS_8);
    match out_buckets {
        8 => run_training::<MaterialCount<OUTPUT_BUCKETS_8>>(),
        32 => run_training::<LayerStacks32>(),
        other => {
            eprintln!("NSCE_OUT_BUCKETS={other}: use 8 or 32");
            std::process::exit(1);
        }
    }
}

fn run_training<OB: OutputBuckets<ChessBoard>>() {
    let out_buckets = OB::BUCKETS;
    let binpacks = std::env::var("NSCE_BINPACKS").expect("NSCE_BINPACKS: comma-separated .binpack paths");
    let binpack_paths: Vec<&str> = binpacks.split(',').collect();
    let smoke = std::env::var("NSCE_SMOKE").is_ok();
    let arch_name = std::env::var("NSCE_ARCH").unwrap_or_else(|_| "layered".to_string());
    let arch_id: i32 = match arch_name.as_str() {
        "simple" => 0,
        "layered" => 1,
        "layered_v3" => 2,
        "layered_v4" => 3,
        "layered_v5" => 4,
        "layered_v6" => 5,
        other => {
            eprintln!("NSCE_ARCH={other}: use layered, layered_v3, layered_v4, layered_v5, layered_v6 or simple");
            std::process::exit(1);
        }
    };
    let layered = arch_id >= 1;
    let is_v3 = arch_id == 2;
    let is_v4 = arch_id == 3;
    let is_v5 = arch_id == 4;
    let is_v6 = arch_id == 5;
    let has_pp3 = is_v5 || is_v6;
    let extra_feats = if is_v6 { V6_EXTRA_FEATURES } else if is_v5 { PP3_FEATURES } else { 0 };
    let rank = env_usize("NSCE_RANK", 32);
    if is_v4 && (rank == 0 || rank > 128) {
        eprintln!("NSCE_RANK={rank}: layered_v4 requires 1..=128");
        std::process::exit(1);
    }
    let loss_power = env_f32("NSCE_LOSS_POWER", 2.0);
    let ft = env_usize("NSCE_FT", 1536);
    if ft == 0 || ft % 64 != 0 || ft > 2048 {
        eprintln!("NSCE_FT={ft}: the engine needs a multiple of 64 up to 2048");
        std::process::exit(1);
    }
    let layout_name = std::env::var("NSCE_LAYOUT").unwrap_or_else(|_| "kb4".to_string());
    let bucket_layout = layout(&layout_name);
    let in_buckets = get_num_buckets(&bucket_layout);
    let w0_bits = env_usize("NSCE_W0_BITS", 8);
    if w0_bits != 8 && w0_bits != 16 {
        eprintln!("NSCE_W0_BITS={w0_bits}: use 8 or 16");
        std::process::exit(1);
    }
    let qa: i16 = if w0_bits == 8 { 127 } else { 255 };
    let use_factoriser = in_buckets > 1;
    let initial_lr = env_f32("NSCE_LR", if layered { 0.0005 } else { 0.001 });
    let final_lr = env_f32("NSCE_LR_FINAL", initial_lr * 0.3f32.powi(5));
    let warmup_batches = env_usize("NSCE_WARMUP_BATCHES", if smoke { 0 } else { 1_000 });
    let sparsity_loss = env_f32("NSCE_SPARSITY_LOSS", 0.0);
    let l0_bias_init = env_f32("NSCE_L0_BIAS_INIT", 0.15);
    let l1_bias_init = env_f32("NSCE_L1_BIAS_INIT", 0.40);
    let l2_bias_init = env_f32("NSCE_L2_BIAS_INIT", 0.35);
    let l1_std_div = env_f32("NSCE_L1_STD_DIV", 4.0);
    let l2_std_div = env_f32("NSCE_L2_STD_DIV", 2.0);
    let batch_size = env_usize("NSCE_BATCH", 16_384);
    let batches_per_superbatch = env_usize("NSCE_BATCHES", if smoke { 2 } else { 6_104 });
    let superbatches = env_usize("NSCE_SUPERBATCHES", if smoke { 1 } else { 100 });
    let loader_threads = env_usize("NSCE_THREADS", if smoke { 2 } else { 4 });
    let batch_queue_size = env_usize("NSCE_QUEUE", if smoke { 2 } else { 32 });
    let wdl_proportion = env_f32("NSCE_WDL", 0.0);
    let wdl_end = env_f32("NSCE_WDL_END", wdl_proportion);
    let eval_scale = env_f32("NSCE_EVAL_SCALE", 400.0);
    let l0w_decay = env_f32("NSCE_L0W_DECAY", 0.01);
    let qat = env_usize("NSCE_QAT", 0) != 0;
    println!("wdl_proportion={wdl_proportion}->{wdl_end} eval_scale={eval_scale} l0w_decay={l0w_decay} sparsity_loss={sparsity_loss} qat={qat}");
    println!("binpacks={binpacks}");
    println!(
        "graph={arch_name} ft={ft} layout={layout_name} in_buckets={in_buckets} out_buckets={out_buckets} w0_bits={w0_bits} qa={qa} lr={initial_lr} batch={batch_size}"
    );

    // l0w is saved with the factoriser folded into every bucket for v1/v2,
    // and as (l0f base, l0w delta) for v3 so king-bucket deltas compress cleanly.
    let merged_l0w = if w0_bits == 8 {
        if use_factoriser {
            SavedFormat::id("l0w")
                .transform(move |store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(in_buckets);
                    weights.into_iter().zip(factoriser).map(|(a, b)| (a + b).clamp(-1.0, 1.0)).collect()
                })
                .round()
                .quantise::<i8>(127)
        } else {
            SavedFormat::id("l0w")
                .transform(|_, weights| weights.into_iter().map(|a| a.clamp(-1.0, 1.0)).collect())
                .round()
                .quantise::<i8>(127)
        }
    } else if use_factoriser {
        SavedFormat::id("l0w")
            .transform(move |store, weights| {
                let factoriser = store.get("l0f").values.f32().repeat(in_buckets);
                weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(255)
    } else {
        SavedFormat::id("l0w").round().quantise::<i16>(255)
    };
    let head = SavedFormat::custom(header(w0_bits, arch_id, ft, in_buckets, out_buckets, &bucket_layout, rank));
    let save_format = if has_pp3 {
        let halfka_elems = in_buckets * 768 * ft;
        let pp3_elems = extra_feats * ft;
        let psqt_halfka_elems = in_buckets * 768 * out_buckets;
        let mut fmt = vec![head];
        if use_factoriser {
            fmt.push(
                SavedFormat::id("l0w")
                    .transform(move |_, _| vec![0.0f32; 768 * ft])
                    .round()
                    .quantise::<i8>(127),
            );
            fmt.push(
                SavedFormat::id("l0w")
                    .transform(move |_, w| w[..halfka_elems].iter().map(|&a| a.clamp(-1.0, 1.0)).collect())
                    .round()
                    .quantise::<i8>(127),
            );
        } else {
            fmt.push(
                SavedFormat::id("l0w")
                    .transform(move |_, w| w[..halfka_elems].iter().map(|&a| a.clamp(-1.0, 1.0)).collect())
                    .round()
                    .quantise::<i8>(127),
            );
        }
        fmt.push(
            SavedFormat::id("l0w")
                .transform(move |_, w| w[halfka_elems..halfka_elems + pp3_elems].iter().map(|&a| a.clamp(-1.0, 1.0)).collect())
                .round()
                .quantise::<i8>(127),
        );
        fmt.push(SavedFormat::id("l0b").round().quantise::<i16>(qa));
        if use_factoriser {
            fmt.push(
                SavedFormat::id("psqt")
                    .transform(move |_, _| vec![0.0f32; 768 * out_buckets])
                    .round()
                    .quantise::<i16>(PSQT_SCALE),
            );
            fmt.push(
                SavedFormat::id("psqt")
                    .transform(move |_, w| w[..psqt_halfka_elems].to_vec())
                    .round()
                    .quantise::<i16>(PSQT_SCALE),
            );
        } else {
            fmt.push(
                SavedFormat::id("psqt")
                    .transform(move |_, w| w[..psqt_halfka_elems].to_vec())
                    .round()
                    .quantise::<i16>(PSQT_SCALE),
            );
        }
        fmt.push(
            SavedFormat::id("psqt")
                .transform(move |_, w| w[psqt_halfka_elems..].to_vec())
                .round()
                .quantise::<i16>(PSQT_SCALE),
        );
        fmt.extend([
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ]);
        fmt
    } else if is_v4 {
        vec![
            head,
            SavedFormat::id("l0f")
                .transform(|_, w| w.into_iter().map(|a| a.clamp(-0.72, 0.72)).collect())
                .round()
                .quantise::<i8>(127),
            // Stored as raw f32 so pack_nsceper2.py can per-rank balance & quantise to i8.
            SavedFormat::id("l0u"),
            SavedFormat::id("l0v").transpose(),
            SavedFormat::id("l0b").round().quantise::<i16>(qa),
            SavedFormat::id("psqtf").round().quantise::<i16>(PSQT_SCALE),
            SavedFormat::id("psqt").round().quantise::<i16>(PSQT_SCALE),
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ]
    } else if is_v3 {
        let mut fmt = vec![head];
        if use_factoriser {
            fmt.push(
                SavedFormat::id("l0f")
                    .transform(|_, w| w.into_iter().map(|a| a.clamp(-0.75, 0.75)).collect())
                    .round()
                    .quantise::<i8>(127),
            );
            fmt.push(
                SavedFormat::id("l0w")
                    .transform(|_, w| w.into_iter().map(|a| a.clamp(-0.24, 0.24)).collect())
                    .round()
                    .quantise::<i8>(127),
            );
        } else {
            fmt.push(
                SavedFormat::id("l0w")
                    .transform(|_, w| w.into_iter().map(|a| a.clamp(-1.0, 1.0)).collect())
                    .round()
                    .quantise::<i8>(127),
            );
        }
        fmt.push(SavedFormat::id("l0b").round().quantise::<i16>(qa));
        if use_factoriser {
            fmt.push(SavedFormat::id("psqtf").round().quantise::<i16>(PSQT_SCALE));
            fmt.push(SavedFormat::id("psqt").round().quantise::<i16>(PSQT_SCALE));
        } else {
            fmt.push(SavedFormat::id("psqt").round().quantise::<i16>(PSQT_SCALE));
        }
        fmt.extend([
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ]);
        fmt
    } else if layered {
        vec![
            head,
            merged_l0w,
            SavedFormat::id("l0b").round().quantise::<i16>(qa),
            // [bucket * 16 + neuron][ft]; the engine regroups it for the sparse kernel.
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ]
    } else {
        vec![
            head,
            merged_l0w,
            SavedFormat::id("l0b").round().quantise::<i16>(qa),
            SavedFormat::id("l1w").round().quantise::<i16>(64).transpose(),
            SavedFormat::id("l1b").round().quantise::<i32>(i32::from(qa) * 64),
        ]
    };

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirroredPP3::new(bucket_layout, has_pp3, is_v6))
        .output_buckets(OB::default())
        .save_format(&save_format)
        .build_custom(|builder, (stm_inputs, ntm_inputs, output_buckets), targets| {
            if has_pp3 {
                let total_in = 768 * in_buckets + extra_feats;
                let mut l0 = Affine {
                    weights: builder.new_weights(
                        "l0w",
                        (ft, total_in),
                        InitSettings::Normal { mean: 0.0, stdev: (2.0 / 32.0_f32).sqrt() },
                    ),
                    bias: builder.new_weights(
                        "l0b",
                        (ft, 1),
                        InitSettings::Normal { mean: l0_bias_init, stdev: 0.02 },
                    ),
                };
                if qat {
                    l0.weights = l0.weights.faux_quantise(qa as f32, true);
                    l0.bias = l0.bias.faux_quantise(qa as f32, true);
                }
                let psqt = builder.new_weights("psqt", Shape::new(out_buckets, total_in), InitSettings::Zeroed);
                let psqt_out = (psqt.matmul(stm_inputs) - psqt.matmul(ntm_inputs)).select(output_buckets);
                let l1_weights = builder.new_weights(
                    "l1w",
                    (out_buckets * L2, ft),
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / ft as f32).sqrt() / l1_std_div },
                );
                let l1 = Affine {
                    weights: if qat { l1_weights.faux_quantise(64.0, true) } else { l1_weights },
                    bias: builder.new_weights(
                        "l1b",
                        (out_buckets * L2, 1),
                        InitSettings::Normal { mean: l1_bias_init, stdev: 0.05 },
                    ),
                };
                let l2 = Affine {
                    weights: builder.new_weights(
                        "l2w",
                        (out_buckets * L3, L2_V3_IN),
                        InitSettings::Normal { mean: 0.0, stdev: (2.0 / L2_V3_IN as f32).sqrt() / l2_std_div },
                    ),
                    bias: builder.new_weights(
                        "l2b",
                        (out_buckets * L3, 1),
                        InitSettings::Normal { mean: l2_bias_init, stdev: 0.05 },
                    ),
                };
                let l3 = builder.new_affine("l3", L3, out_buckets);
                let half = |input, start, end| l0.slice(start, end).forward(input).crelu();
                let stm = half(stm_inputs, 0, ft / 2) * half(stm_inputs, ft / 2, ft);
                let ntm = half(ntm_inputs, 0, ft / 2) * half(ntm_inputs, ft / 2, ft);
                let l0_out = stm.concat(ntm);
                let l0_out = if qat { l0_out.faux_quantise(qa as f32, true) } else { l0_out };
                let l1_out = l1.forward(l0_out).select(output_buckets);
                let core = l1_out.slice_rows(0, 15);
                let skip = l1_out.slice_rows(15, 16);
                let h1 = core.screlu().concat(core.crelu());
                let h2 = l2.forward(h1).select(output_buckets).screlu();
                let out = l3.forward(h2).select(output_buckets) + skip + psqt_out;
                let mut loss = if (loss_power - 2.0).abs() < 1e-4 {
                    out.sigmoid().squared_error(targets)
                } else {
                    out.sigmoid().power_error(targets, loss_power)
                };
                if sparsity_loss > 0.0 {
                    let l0_norm = l0_out.reduce_sum_rows() / (ft as f32);
                    loss = loss + sparsity_loss * l0_norm;
                }
                return (out, loss);
            }
            if is_v4 {
                let l0f = builder.new_weights(
                    "l0f",
                    Shape::new(ft, 768),
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / 32.0_f32).sqrt() },
                );
                let l0u = builder.new_weights("l0u", Shape::new(rank, 768 * in_buckets), InitSettings::Zeroed);
                let l0v = builder.new_weights(
                    "l0v",
                    Shape::new(ft, rank),
                    InitSettings::Normal { mean: 0.0, stdev: 0.08 },
                );
                let l0b = builder.new_weights(
                    "l0b",
                    Shape::new(ft, 1),
                    InitSettings::Normal { mean: l0_bias_init, stdev: 0.02 },
                );
                let l0f_rep = (if qat { l0f.faux_quantise(qa as f32, true) } else { l0f }).repeat(in_buckets);
                let l0b_eff = if qat { l0b.faux_quantise(qa as f32, true) } else { l0b };
                let ft_pass = |input| l0f_rep.matmul(input) + l0v.matmul(l0u.matmul(input)) + l0b_eff;
                let stm_acc = ft_pass(stm_inputs);
                let ntm_acc = ft_pass(ntm_inputs);
                let stm = stm_acc.slice_rows(0, ft / 2).crelu() * stm_acc.slice_rows(ft / 2, ft).crelu();
                let ntm = ntm_acc.slice_rows(0, ft / 2).crelu() * ntm_acc.slice_rows(ft / 2, ft).crelu();
                let l0_out = stm.concat(ntm);
                let l0_out = if qat { l0_out.faux_quantise(qa as f32, true) } else { l0_out };

                let psqtf = builder.new_weights("psqtf", Shape::new(out_buckets, 768), InitSettings::Zeroed);
                let psqt = builder.new_weights("psqt", Shape::new(out_buckets, 768 * in_buckets), InitSettings::Zeroed)
                    + psqtf.repeat(in_buckets);
                let psqt_out = (psqt.matmul(stm_inputs) - psqt.matmul(ntm_inputs)).select(output_buckets);

                let l1_weights = builder.new_weights(
                    "l1w",
                    (out_buckets * L2, ft),
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / ft as f32).sqrt() / l1_std_div },
                );
                let l1 = Affine {
                    weights: if qat { l1_weights.faux_quantise(64.0, true) } else { l1_weights },
                    bias: builder.new_weights(
                        "l1b",
                        (out_buckets * L2, 1),
                        InitSettings::Normal { mean: l1_bias_init, stdev: 0.05 },
                    ),
                };
                let l2 = Affine {
                    weights: builder.new_weights(
                        "l2w",
                        (out_buckets * L3, L2_V3_IN),
                        InitSettings::Normal { mean: 0.0, stdev: (2.0 / L2_V3_IN as f32).sqrt() / l2_std_div },
                    ),
                    bias: builder.new_weights(
                        "l2b",
                        (out_buckets * L3, 1),
                        InitSettings::Normal { mean: l2_bias_init, stdev: 0.05 },
                    ),
                };
                let l3 = builder.new_affine("l3", L3, out_buckets);
                let l1_out = l1.forward(l0_out).select(output_buckets);
                let core = l1_out.slice_rows(0, 15);
                let skip = l1_out.slice_rows(15, 16);
                let h1 = core.screlu().concat(core.crelu());
                let h2 = l2.forward(h1).select(output_buckets).screlu();
                let out = l3.forward(h2).select(output_buckets) + skip + psqt_out;
                let mut loss = if (loss_power - 2.0).abs() < 1e-4 {
                    out.sigmoid().squared_error(targets)
                } else {
                    out.sigmoid().power_error(targets, loss_power)
                };
                if sparsity_loss > 0.0 {
                    let l0_norm = l0_out.reduce_sum_rows() / (ft as f32);
                    loss = loss + sparsity_loss * l0_norm;
                }
                return (out, loss);
            }
            let mut l0 = if layered {
                // Same anti-collapse init proven in bullet_nsce_hl_binpack.rs (commit 6287e9b):
                // small FT bias lift + shrunk hidden weights + positive hidden biases keep
                // every SCReLU unit strictly inside (0, 1), off both walls.
                // For factorised v3 nets, initialise the shared base (l0f) with Normal and
                // keep the per-bucket residual (l0w) Zeroed so bucket deltas stay sparse
                // and compress tightly under gzip.
                let l0w_init = if is_v3 && use_factoriser {
                    InitSettings::Zeroed
                } else {
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / 32.0_f32).sqrt() }
                };
                Affine {
                    weights: builder.new_weights("l0w", (ft, 768 * in_buckets), l0w_init),
                    bias: builder.new_weights(
                        "l0b",
                        (ft, 1),
                        InitSettings::Normal { mean: l0_bias_init, stdev: 0.02 },
                    ),
                }
            } else {
                let a = builder.new_affine("l0", 768 * in_buckets, ft);
                a.init_with_effective_input_size(32);
                a
            };
            if use_factoriser {
                let l0f_init = if is_v3 {
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / 32.0_f32).sqrt() }
                } else {
                    InitSettings::Zeroed
                };
                let l0f = builder.new_weights("l0f", Shape::new(ft, 768), l0f_init);
                l0.weights = l0.weights + l0f.repeat(in_buckets);
            }
            if qat {
                l0.weights = l0.weights.faux_quantise(qa as f32, true);
                l0.bias = l0.bias.faux_quantise(qa as f32, true);
            }
            if is_v3 {
                let mut psqt = builder.new_weights(
                    "psqt",
                    Shape::new(out_buckets, 768 * in_buckets),
                    InitSettings::Zeroed,
                );
                if use_factoriser {
                    let psqtf = builder.new_weights("psqtf", Shape::new(out_buckets, 768), InitSettings::Zeroed);
                    psqt = psqt + psqtf.repeat(in_buckets);
                }
                let psqt_out = (psqt.matmul(stm_inputs) - psqt.matmul(ntm_inputs)).select(output_buckets);
                let l1_weights = builder.new_weights(
                    "l1w",
                    (out_buckets * L2, ft),
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / ft as f32).sqrt() / l1_std_div },
                );
                let l1 = Affine {
                    weights: if qat { l1_weights.faux_quantise(64.0, true) } else { l1_weights },
                    bias: builder.new_weights(
                        "l1b",
                        (out_buckets * L2, 1),
                        InitSettings::Normal { mean: l1_bias_init, stdev: 0.05 },
                    ),
                };
                let l2 = Affine {
                    weights: builder.new_weights(
                        "l2w",
                        (out_buckets * L3, L2_V3_IN),
                        InitSettings::Normal { mean: 0.0, stdev: (2.0 / L2_V3_IN as f32).sqrt() / l2_std_div },
                    ),
                    bias: builder.new_weights(
                        "l2b",
                        (out_buckets * L3, 1),
                        InitSettings::Normal { mean: l2_bias_init, stdev: 0.05 },
                    ),
                };
                let l3 = builder.new_affine("l3", L3, out_buckets);
                let half = |input, start, end| l0.slice(start, end).forward(input).crelu();
                let stm = half(stm_inputs, 0, ft / 2) * half(stm_inputs, ft / 2, ft);
                let ntm = half(ntm_inputs, 0, ft / 2) * half(ntm_inputs, ft / 2, ft);
                let l0_out = stm.concat(ntm);
                let l0_out = if qat { l0_out.faux_quantise(qa as f32, true) } else { l0_out };
                let l1_out = l1.forward(l0_out).select(output_buckets);
                let core = l1_out.slice_rows(0, 15);
                let skip = l1_out.slice_rows(15, 16);
                let h1 = core.screlu().concat(core.crelu());
                let h2 = l2.forward(h1).select(output_buckets).screlu();
                let out = l3.forward(h2).select(output_buckets) + skip + psqt_out;
                let mut loss = out.sigmoid().squared_error(targets);
                if sparsity_loss > 0.0 {
                    let l0_norm = l0_out.reduce_sum_rows() / (ft as f32);
                    loss = loss + sparsity_loss * l0_norm;
                }
                (out, loss)
            } else if layered {
                let l1_weights = builder.new_weights(
                    "l1w",
                    (out_buckets * L2, ft),
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / ft as f32).sqrt() / l1_std_div },
                );
                let l1 = Affine {
                    weights: if qat { l1_weights.faux_quantise(64.0, true) } else { l1_weights },
                    bias: builder.new_weights(
                        "l1b",
                        (out_buckets * L2, 1),
                        InitSettings::Normal { mean: l1_bias_init, stdev: 0.05 },
                    ),
                };
                let l2 = Affine {
                    weights: builder.new_weights(
                        "l2w",
                        (out_buckets * L3, L2),
                        InitSettings::Normal { mean: 0.0, stdev: (2.0 / L2 as f32).sqrt() / l2_std_div },
                    ),
                    bias: builder.new_weights(
                        "l2b",
                        (out_buckets * L3, 1),
                        InitSettings::Normal { mean: l2_bias_init, stdev: 0.05 },
                    ),
                };
                let l3 = builder.new_affine("l3", L3, out_buckets);
                // pairwise CReLU: first half times second half of each accumulator
                let half = |input, start, end| l0.slice(start, end).forward(input).crelu();
                let stm = half(stm_inputs, 0, ft / 2) * half(stm_inputs, ft / 2, ft);
                let ntm = half(ntm_inputs, 0, ft / 2) * half(ntm_inputs, ft / 2, ft);
                let l0_out = stm.concat(ntm);
                let l0_out = if qat { l0_out.faux_quantise(qa as f32, true) } else { l0_out };
                let h1 = l1.forward(l0_out).select(output_buckets).screlu();
                let h2 = l2.forward(h1).select(output_buckets).screlu();
                let out = l3.forward(h2).select(output_buckets);
                let mut loss = out.sigmoid().squared_error(targets);
                if sparsity_loss > 0.0 {
                    let l0_norm = l0_out.reduce_sum_rows() / (ft as f32);
                    loss = loss + sparsity_loss * l0_norm;
                }
                (out, loss)
            } else {
                let l1 = builder.new_affine("l1", 2 * ft, out_buckets);
                let stm = l0.forward(stm_inputs).screlu();
                let ntm = l0.forward(ntm_inputs).screlu();
                let out = l1.forward(stm.concat(ntm)).select(output_buckets);
                let loss = out.sigmoid().squared_error(targets);
                (out, loss)
            }
        });

    // Keep merged FT weights inside the quantised range ([-0.99, 0.99] for i8).
    if has_pp3 {
        trainer.optimiser.set_params_for_weight(
            "l0w",
            AdamWParams { decay: l0w_decay, max_weight: 0.99, min_weight: -0.99, ..Default::default() },
        );
        trainer.optimiser.set_params_for_weight(
            "psqt",
            AdamWParams { max_weight: 10.0, min_weight: -10.0, ..Default::default() },
        );
    } else if is_v4 {
        let u_clip = env_f32("NSCE_V4_U_CLIP", 0.14);
        let v_clip = env_f32("NSCE_V4_V_CLIP", 0.16);
        let uv_decay = env_f32("NSCE_V4_UV_DECAY", 0.02);
        trainer.optimiser.set_params_for_weight(
            "l0f",
            AdamWParams { max_weight: 0.72, min_weight: -0.72, ..Default::default() },
        );
        trainer.optimiser.set_params_for_weight(
            "l0u",
            AdamWParams { decay: uv_decay, max_weight: u_clip, min_weight: -u_clip, ..Default::default() },
        );
        trainer.optimiser.set_params_for_weight(
            "l0v",
            AdamWParams { decay: uv_decay, max_weight: v_clip, min_weight: -v_clip, ..Default::default() },
        );
        trainer.optimiser.set_params_for_weight(
            "psqtf",
            AdamWParams { max_weight: 10.0, min_weight: -10.0, ..Default::default() },
        );
        trainer.optimiser.set_params_for_weight(
            "psqt",
            AdamWParams { decay: l0w_decay, max_weight: 10.0, min_weight: -10.0, ..Default::default() },
        );
    } else if w0_bits == 8 && use_factoriser {
        trainer.optimiser.set_params_for_weight(
            "l0f",
            AdamWParams { max_weight: 0.75, min_weight: -0.75, ..Default::default() },
        );
        trainer.optimiser.set_params_for_weight(
            "l0w",
            AdamWParams { decay: l0w_decay, max_weight: 0.24, min_weight: -0.24, ..Default::default() },
        );
    } else {
        let stricter_clipping = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", stricter_clipping);
        if use_factoriser {
            trainer.optimiser.set_params_for_weight("l0f", stricter_clipping);
        }
    }
    if is_v3 {
        // PSQT is quantised to i16 at scale 128 (±256 eval units); widen from
        // default ±1.98 (±792 cp) so queens (~2.4) never clip.
        if use_factoriser {
            trainer.optimiser.set_params_for_weight(
                "psqtf",
                AdamWParams { max_weight: 10.0, min_weight: -10.0, ..Default::default() },
            );
            trainer.optimiser.set_params_for_weight(
                "psqt",
                AdamWParams { decay: l0w_decay, max_weight: 10.0, min_weight: -10.0, ..Default::default() },
            );
        } else {
            trainer.optimiser.set_params_for_weight(
                "psqt",
                AdamWParams { max_weight: 10.0, min_weight: -10.0, ..Default::default() },
            );
        }
    }

    let output_directory = std::env::var("NSCE_CHECKPOINT_DIR").unwrap_or_else(|_| {
        if smoke {
            "../../tmp/bullet_smoke_kb_binpack".to_string()
        } else {
            "../../train/bullet_checkpoints_kb_binpack".to_string()
        }
    });
    std::fs::create_dir_all(&output_directory).ok();
    let graph_sha = training_source_sha256();
    // Resuming must continue the same run: same graph source, data and
    // schedule length (the cosine LR depends on the number of superbatches).
    let data_id = data_identity(&binpack_paths);
    println!("data={data_id} superbatches={superbatches} batches_per_superbatch={batches_per_superbatch}");
    let filter_name = std::env::var("NSCE_FILTER").unwrap_or_else(|_| "legacy".to_string());
    let max_score: u16 = env_usize("NSCE_MAX_SCORE", if filter_name == "clean" { 2_500 } else { 10_000 }) as u16;
    if filter_name != "clean" && filter_name != "legacy" {
        eprintln!("NSCE_FILTER={filter_name}: use clean or legacy");
        std::process::exit(1);
    }
    let filter_spec = format!("{filter_name}:{max_score}");
    println!("filter={filter_spec}");
    let init_ckpt = std::env::var("NSCE_INIT_CKPT").unwrap_or_default();
    let init_tag = if init_ckpt.is_empty() {
        String::new()
    } else {
        format!(" init={init_ckpt}")
    };
    let graph_id = format!(
        "kb arch={arch_name} ft={ft} layout={layout_name} rank={rank} pow={loss_power:.2} out_buckets={out_buckets} w0_bits={w0_bits} qat={qat} filter={filter_spec} lr={initial_lr}->{final_lr:.6} warmup={warmup_batches} l1b={l1_bias_init:.2} batch={batch_size} wdl={wdl_proportion:.4}-{wdl_end:.4} scale={eval_scale:.1} l0wd={l0w_decay:.4} sp={sparsity_loss:.4} superbatches={superbatches}x{batches_per_superbatch} data={data_id}{init_tag} sha256={graph_sha}"
    );
    ensure_graph_dir(Path::new(&output_directory), &graph_id);

    let resume = std::env::var("NSCE_RESUME").ok().as_deref() != Some("0");
    let mut start_superbatch = env_usize("NSCE_START", 1);
    if resume && start_superbatch == 1 {
        if let Some((n, path)) = latest_checkpoint(Path::new(&output_directory)) {
            println!("resume checkpoint {} (superbatch {})", path.display(), n);
            trainer.load_from_checkpoint(path.to_str().expect("checkpoint path"));
            start_superbatch = n + 1;
        } else if !init_ckpt.is_empty() {
            println!("init checkpoint {init_ckpt}");
            trainer.load_from_checkpoint(&init_ckpt);
        }
    } else if start_superbatch > 1 {
        let path = format!("{output_directory}/nsce-{}", start_superbatch - 1);
        println!("resume checkpoint {path}");
        trainer.load_from_checkpoint(&path);
    } else if !init_ckpt.is_empty() {
        println!("init checkpoint {init_ckpt}");
        trainer.load_from_checkpoint(&init_ckpt);
    }
    if start_superbatch > superbatches {
        println!("already trained through superbatch {superbatches}; skip");
        return;
    }

    let schedule = TrainingSchedule {
        net_id: "nsce".to_string(),
        eval_scale,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch,
            start_superbatch,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::LinearWDL { start: wdl_proportion, end: wdl_end },
        lr_scheduler: lr::Warmup {
            inner: lr::CosineDecayLR {
                initial_lr,
                final_lr,
                final_superbatch: superbatches,
            },
            warmup_batches,
        },
        save_rate: env_usize("NSCE_SAVE_RATE", if smoke { 1 } else { 10 }),
    };

    let settings = LocalSettings {
        threads: loader_threads,
        test_set: None,
        output_directory: output_directory.as_str(),
        batch_queue_size,
    };
    // Data quality filter:
    //   legacy: skip opening (<16), checks, captures/promotions, |score| > max_score.
    //   clean:  also cap decided scores (default 2500 cp), drop trivial dead-draw
    //           endgames (<=4 pieces & |score|<20, or exact-0 draws at ply>=80),
    //           and drop strong score/WDL contradictions (|score|>=500 opposite to result).
    let use_clean = filter_name == "clean";
    let filter = move |entry: &TrainingDataEntry| -> bool {
        if entry.ply < 16
            || entry.pos.is_checked(entry.pos.side_to_move())
            || entry.score.unsigned_abs() > max_score
            || entry.mv.mtype() != MoveType::Normal
            || entry.pos.piece_at(entry.mv.to()).piece_type() != PieceType::None
        {
            return false;
        }
        if use_clean {
            if entry.pos.occupied().count() <= 4 && entry.score.unsigned_abs() < 20 {
                return false;
            }
            if entry.score == 0 && entry.result == 0 && entry.ply >= 80 {
                return false;
            }
            if (entry.score >= 500 && entry.result < 0) || (entry.score <= -500 && entry.result > 0) {
                return false;
            }
        }
        true
    };
    let buffer_mb = env_usize("NSCE_BUFFER_MB", 4096);
    let dataloader = SfBinpackLoader::new_concat_multiple(&binpack_paths, buffer_mb, loader_threads, filter);
    trainer.run(&schedule, &settings, &dataloader);
}

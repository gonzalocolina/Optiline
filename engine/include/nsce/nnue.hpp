#pragma once

#include "nsce/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace nsce {

class Position;

// Compact incremental NNUE: 768 PS features -> H hidden -> 1 (centipawns).
// King-aware variants:
//   NSCEHFKP — 16 king buckets × 768 (legacy HalfKA-lite)
//   NSCEKAT1 — 32 horizontally-mirrored buckets × 768 + 12-dim tactical residual
// Dual-perspective bullet net (NSCEPER1):
//   MLP: Chess768 FT L1=512, pairwise CReLU, L2=32/L3=32 pair-act (CReLU∥SCReLU),
//        skip = CReLU of last two L2 neurons. SF19-shaped, not a clone of SFNNv16 (no)
//        L1=1024, HalfKA, PP_3Wide, or .nnue weights).
//   Simple: (768→N)×2 SCReLU → 1 (header l2=l3=0). buckets=0 is one output;
//        buckets=8 picks the output weights by piece count.
//   HL: (768→N)×2 SCReLU → 32 SCReLU → 1 (header buckets=0, l2=32, l3=1).
//   N is any multiple of 16 up to kPer1MaxFt.
// King-bucketed dual-perspective net (NSCEPER2), see tools/pack_nsceper2.py:
//   inputs 768 × in_buckets, the bucket picked by the perspective's own king and
//   the board mirrored left-right when that king stands on files e–h (bullet's
//   ChessBucketsMirrored). Two heads:
//   simple:  (768·B→N)×2 SCReLU → 8 material output buckets (v2).
//   layered: (768·B→N)×2 pairwise CReLU → N int8 → 16 SCReLU → 32 SCReLU → 1,
//            8 material output buckets, float after the first layer (v3).
//   HalfKA / threats / pawn-pairs stay a later generation.
struct NnueNet {
  static constexpr int kFeatures = 12 * 64;
  static constexpr int kHidden = 128;
  static constexpr int kKingBuckets = 16;
  static constexpr int kKatBuckets = 32;
  static constexpr int kHalfKpFeatures = kKingBuckets * kFeatures;
  static constexpr int kKatFeatures = kKatBuckets * kFeatures;
  static constexpr int kThreatDim = 12;
  static constexpr int kWeightScale = 64;  // int16 weights; activate / scale
  static constexpr int kPer1Hidden = 512;
  static constexpr int kPer1SimpleHidden = 512;
  static constexpr int kPer1Hl = 32;
  // Accumulator capacity. PER1 nets stop at kPer1MaxFt (the SCReLU kernel's
  // int32 lanes); PER2 nets go up to kPer2MaxFt.
  static constexpr int kPer1Acc = 2048;
  static constexpr int kPer1MaxFt = 1024;
  static constexpr int kPer2MaxFt = kPer1Acc;
  static constexpr int kPer2MaxInBuckets = 32;
  static constexpr int kPer2MaxOutBuckets = 32;
  static constexpr int kPer2PP3Features = 1536;
  static constexpr int kPer2PawnStructFeatures = 384;
  static constexpr int kPer2KingShieldFeatures = 144;
  static constexpr int kPer2V6ExtraFeatures = kPer2PP3Features + kPer2PawnStructFeatures + kPer2KingShieldFeatures;
  static constexpr int kPer2L2 = 16;
  static constexpr int kPer2L2V3In = 30;  // 15 SCReLU + 15 CReLU (l1[15] is linear skip)
  static constexpr int kPer2L3 = 32;
  static constexpr int kPer2PsqtScale = 128;
  static constexpr int kPer1L2 = 32;
  static constexpr int kPer1L3 = 32;
  static constexpr int kPer1L2Act = 2 * kPer1L2;
  static constexpr int kPer1L3Act = 2 * kPer1L3;
  static_assert(kPer1Acc % 16 == 0, "PER1 accumulator AVX2 kernels step by 16");
  static_assert(kPer1Hidden <= kPer1Acc && kPer1SimpleHidden <= kPer1Acc);
  static_assert(kPer1L2 % 8 == 0 && kPer1L3 % 8 == 0, "PER1 GEMM AVX2 kernels step by 8");
  static_assert(kPer1L2Act % 8 == 0 && kPer1L3Act % 8 == 0, "PER1 pair-act GEMM AVX2 step by 8");
  static constexpr int kPer1Buckets = 8;
  static constexpr int kPer1QA = 255;
  static constexpr int kPer1QB = 64;
  static constexpr int kPer1Scale = 400;

  bool loaded = false;
  bool halfkp = false;
  bool kat = false;
  bool per1 = false;
  bool per1_simple = false;
  bool per1_hl = false;
  int per1_ft = kPer1Hidden;
  std::array<std::array<int16_t, kHidden>, kFeatures> w0{};
  std::array<int16_t, kHidden> b0{};
  std::array<int16_t, kHidden> w1{};
  std::vector<std::array<int16_t, kHidden>> halfkp_w0{};
  std::array<int16_t, 2 * kHidden> halfkp_w1{};
  std::array<int16_t, kThreatDim> w_threat{};
  int32_t b1 = 0;
  std::vector<int16_t> per1_w0{};
  alignas(32) std::array<int16_t, kPer1Acc> per1_b0{};
  // Simple output layer: [per1_out_buckets][2 * per1_ft] weights, one bias each.
  int per1_out_buckets = 1;
  std::vector<int16_t> per1_simple_w1{};
  std::array<int32_t, kPer1Buckets> per1_simple_b1{};
  // True when x * w fits int16 for every SCReLU input x in [0, qa], so the
  // AVX2 kernel can square in 16 bits. Bullet clips weights to ±1.98 (±127).
  bool per1_fast = false;
  std::vector<int16_t> per1_hl_w1{};
  std::array<int32_t, kPer1Hl> per1_hl_b1{};
  std::array<int16_t, kPer1Hl> per1_hl_w2{};
  int32_t per1_hl_b2 = 0;
  alignas(32) std::array<std::array<std::array<int16_t, kPer1Hidden>, kPer1L2>, kPer1Buckets> per1_l1w{};
  std::array<std::array<int32_t, kPer1L2>, kPer1Buckets> per1_l1b{};
  alignas(32) std::array<std::array<std::array<int16_t, kPer1L2Act>, kPer1L3>, kPer1Buckets> per1_l2w{};
  std::array<std::array<int32_t, kPer1L3>, kPer1Buckets> per1_l2b{};
  alignas(32) std::array<std::array<int16_t, kPer1L3Act>, kPer1Buckets> per1_l3w{};
  std::array<int32_t, kPer1Buckets> per1_l3b{};
  int per1_qa = kPer1QA;
  int per1_qb = kPer1QB;
  int per1_scale = kPer1Scale;

  // NSCEPER2. per1 is also set, so eval.cpp treats it as a PER1 net
  // (finish_per1, faded extras); per1_ft, per1_b0, per1_qa/qb/scale,
  // per1_out_buckets, per1_simple_w1/b1 and per1_fast carry over unchanged.
  bool per2 = false;
  bool per2_layered = false;
  bool per2_v3 = false;
  bool per2_has_psqt = false;
  bool per2_has_pp3 = false;
  bool per2_has_psk = false;
  bool per2_i8 = false;
  int per2_in_buckets = 1;
  int per2_pair_shift = 0;
  std::array<uint8_t, 32> per2_layout{};   // as stored: rank-major, files a–d
  std::array<uint8_t, 64> per2_bucket{};   // expanded to every king square
  std::vector<int16_t> per2_w0{};          // v1: [in_buckets * 768][ft] int16
  std::vector<int8_t> per2_w0_i8{};        // v2/v3/v4/v5: [in_buckets * 768][ft] int8
  std::vector<int8_t> per2_pp3_w0{};       // v5: [kPer2PP3Features][ft] int8 (PP_3Wide pawn pairs)
  std::vector<int16_t> per2_pp3_psqt{};    // v5: [kPer2PP3Features][8] int16
  std::vector<int16_t> per2_psqt{};        // v3/v4/v5: [in_buckets * 768][8] int16 (scale kPer2PsqtScale)
  // Layered head. l1w is regrouped for the sparse kernel:
  // [out bucket][ft / 4 input chunks][kPer2L2 outputs][4 inputs].
  std::vector<int8_t> per2_l1w{};
  // WASM SIMD128 has no u8 x i8 dot product, so its kernel reads the same
  // weights widened to int16, in pairs of inputs: [bucket][ft / 2][kPer2L2][2].
  // Built only for that target.
  std::vector<int16_t> per2_l1w16{};
  std::vector<float> per2_l1b{};           // [bucket][kPer2L2]
  std::vector<float> per2_l2w{};           // [bucket][kPer2L2 inputs][kPer2L3 outputs]
  std::vector<float> per2_l2b{};           // [bucket][kPer2L3]
  std::vector<float> per2_l3w{};           // [bucket][kPer2L3]
  std::vector<float> per2_l3b{};           // [bucket]
  float per2_l1_dequant = 0.0f;
  // Changes on every successful load, so refresh caches know to start over.
  uint64_t serial = 0;
};

// Per-thread cache of king-bucket accumulators (a "finny table"). An entry
// holds one perspective's accumulator for one bucket and mirror, plus the
// pieces it was built from; a refresh only adds and removes what changed.
struct NnueRefreshCache {
  uint64_t serial = 0;
  int ft = 0;
  int slots = 0;
  std::vector<int16_t> acc{};                     // [slot][ft]
  std::vector<std::array<int32_t, NnueNet::kPer2MaxOutBuckets>> psqt{};     // [slot][out_buckets] (v3/v4/v5 PSQT)
  std::vector<std::array<Bitboard, 12>> pieces{};  // [slot][piece]
};

struct NnueAccumulator {
  alignas(32) std::array<int16_t, NnueNet::kHidden> v{};
  alignas(32) std::array<std::array<int16_t, NnueNet::kHidden>, 2> half{};
  alignas(32) std::array<std::array<int16_t, NnueNet::kPer1Acc>, 2> per1{};
  alignas(32) std::array<std::array<int32_t, NnueNet::kPer2MaxOutBuckets>, 2> psqt{};
  std::array<uint8_t, 2> king_bucket{};
  std::array<uint8_t, 2> mirror{};
  std::array<uint8_t, 2> king_sq{};
  std::array<Bitboard, 2> pawns{};
  uint8_t piece_count = 0;
  uint8_t has_queens = 0;
  mutable std::array<int16_t, NnueNet::kThreatDim> threats{};
  mutable uint8_t threats_stm = WHITE;
  mutable bool threats_valid = false;
};

struct NnueDirtyPieces {
  uint8_t num_sub = 0;
  uint8_t num_add = 0;
  std::array<Piece, 2> sub_pc{};
  std::array<Square, 2> sub_sq{};
  std::array<Piece, 2> add_pc{};
  std::array<Square, 2> add_sq{};
};

struct NnueAccNode {
  NnueAccumulator acc{};
  NnueDirtyPieces dirty{};
  std::array<bool, 2> computed{false, false};
  std::array<bool, 2> needs_refresh{false, false};
};

class Nnue {
 public:
  Nnue() = default;
  static Nnue& instance();

  bool load(const std::string& path);
  bool load_from_memory(const uint8_t* data, std::size_t size);
  bool load_default_from_hce();  // PST-distilled linear init (no external file)
  bool enabled() const { return net_.loaded; }
  bool uses_king_buckets() const { return net_.loaded && (net_.halfkp || net_.kat); }
  bool uses_kat() const { return net_.loaded && net_.kat; }
  bool uses_per1() const { return net_.loaded && net_.per1; }
  bool uses_per2() const { return net_.loaded && net_.per2; }
  // King moves can change the feature set of the mover's perspective.
  bool king_moves_refresh() const { return net_.loaded && (net_.halfkp || net_.kat || net_.per2); }
  void set_enabled(bool on) { enabled_ = on && net_.loaded; }
  bool is_enabled() const { return enabled_ && net_.loaded; }

  void refresh(const Position& pos, NnueAccumulator& acc) const;
  void add_piece(NnueAccumulator& acc, Piece pc, Square sq) const;
  void remove_piece(NnueAccumulator& acc, Piece pc, Square sq) const;
  void update_king_move(NnueAccumulator& acc, const Position& pos, Piece king, Square from,
                        Square to) const;
  void materialize(const Position& pos, std::vector<NnueAccNode>& stack, int ply) const;

  // Score from side-to-move perspective (centipawns).
  int evaluate(const NnueAccumulator& acc, Color stm) const;
  int evaluate(const Position& pos) const;

  const NnueNet& net() const { return net_; }

 private:
  bool load_impl(const std::string& path);
  void add_piece_for(NnueAccumulator& acc, Color perspective, Piece pc, Square sq) const;
  void remove_piece_for(NnueAccumulator& acc, Color perspective, Piece pc, Square sq) const;
  void refresh_perspective(const Position& pos, NnueAccumulator& acc, Color perspective) const;

  // NSCEPER2 (nnue_per2.cpp).
  bool load_per2(std::FILE* in, uint64_t file_size);
  bool load_per2_bytes(const uint8_t* body, std::size_t body_len);
  void per2_set_king(NnueAccumulator& acc, Color perspective, Square king) const;
  void per2_add(NnueAccumulator& acc, Piece pc, Square sq) const;
  void per2_remove(NnueAccumulator& acc, Piece pc, Square sq) const;
  void per2_king_move(NnueAccumulator& acc, const Position& pos, Piece king, Square from, Square to) const;
  void per2_refresh_perspective(const Position& pos, NnueAccumulator& acc, Color perspective) const;
  void per2_refresh(const Position& pos, NnueAccumulator& acc) const;
  int per2_evaluate(const NnueAccumulator& acc, Color stm) const;

  NnueNet net_{};
  bool enabled_ = true;
};

inline int nnue_feature(Piece pc, Square sq) {
  return static_cast<int>(pc) * 64 + static_cast<int>(sq);
}

inline int per1_feature(Color perspective, Piece pc, Square sq) {
  int oriented_sq = perspective == WHITE ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
  int oriented_pc = static_cast<int>(pc);
  if (perspective == BLACK) oriented_pc += (pc < 6 ? 6 : -6);
  return oriented_pc * 64 + oriented_sq;
}

// bullet's ChessBucketsMirrored: the king square is read from the
// perspective's side of the board, files e–h are mirrored onto d–a, and a
// 32-entry layout (rank-major, files a–d) names each square's bucket.
inline int per2_mirror(Color perspective, Square king) {
  const int oriented = perspective == WHITE ? static_cast<int>(king) : (static_cast<int>(king) ^ 56);
  return (oriented & 7) > 3 ? 7 : 0;
}

inline int per2_feature(Color perspective, int bucket, int mirror, Piece pc, Square sq) {
  return bucket * NnueNet::kFeatures + (per1_feature(perspective, pc, sq) ^ mirror);
}

std::array<uint8_t, 64> per2_expand_layout(const std::array<uint8_t, 32>& layout);

inline int per1_output_bucket(int piece_count) {
  const int n = std::clamp(piece_count, 2, 32);
  return (n - 2) / 4;
}

int halfkp_king_bucket(Color perspective, Square king);
int halfkp_feature(Color perspective, int king_bucket, Piece pc, Square sq);
int kat_king_bucket(Color perspective, Square king, int& mirror);
int kat_feature(Color perspective, int king_bucket, int mirror, Piece pc, Square sq);
void kat_threats(const Position& pos, Color stm, int threats[NnueNet::kThreatDim]);

}  // namespace nsce

// NSCEPER2 (king buckets, mirroring, simple and layered heads).
//
// The reference here maps features the way bullet's ChessBucketsMirrored does
// on a side-to-move-relative board (bulletformat::ChessBoard), not through the
// engine's per2_feature, so the engine is checked against the trainer's view.

#include "nsce/bitboard.hpp"
#include "nsce/board.hpp"
#include "nsce/eval.hpp"
#include "nsce/movegen.hpp"
#include "nsce/nnue.hpp"
#include "nsce/zobrist.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <vector>

namespace nsce::per2_detail {
void pairwise_reference(const int16_t* acc, uint8_t* out, int half, int qa, int shift);
void pairwise_fast(const int16_t* acc, uint8_t* out, int half, int qa, int shift);
void l1_reference(const uint8_t* in, int n, const int8_t* w, int32_t* out);
void l1_fast(const uint8_t* in, int n, const int8_t* w, int32_t* out);
void l1_pairs(const uint8_t* in, int n, const int8_t* w, int32_t* out);
int64_t screlu_reference(const int16_t* acc, const int16_t* w, int n, int qa);
int64_t screlu_fast(const int16_t* acc, const int16_t* w, int n, int qa);
}  // namespace nsce::per2_detail

using namespace nsce;

namespace {

constexpr int kL2 = NnueNet::kPer2L2;
constexpr int kL3 = NnueNet::kPer2L3;

// bullet examples/progression/4_multi_layer.rs
constexpr std::array<uint8_t, 32> kLayout10 = {0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
                                               8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9};

struct Per2Flat {
  int arch = 0;
  int ft = 64;
  int in_buckets = 1;
  int out_buckets = 8;
  int qa = 255;
  int qb = 64;
  int scale = 400;
  int shift = 0;
  int version = 1;
  std::array<uint8_t, 32> layout{};
  std::vector<int16_t> w0, b0;
  std::vector<int16_t> w1;  // simple: [out][2 ft]
  std::vector<int32_t> b1;
  std::vector<int8_t> l1w;  // layered: [out][16][ft]
  std::vector<float> l1b, l2w, l2b, l3w, l3b;  // l2w: [out][32][16]
};

void write_per2(const std::filesystem::path& path, const Per2Flat& f) {
  std::ofstream out(path, std::ios::binary);
  out.write("NSCEPER2", 8);
  const int32_t l2 = f.arch == 1 ? kL2 : 0;
  const int32_t l3 = f.arch == 1 ? kL3 : 0;
  const int32_t h[11] = {f.version, f.arch, f.ft, f.in_buckets, f.out_buckets, l2, l3, f.qa, f.qb, f.scale, f.shift};
  out.write(reinterpret_cast<const char*>(h), sizeof(h));
  out.write(reinterpret_cast<const char*>(f.layout.data()), 32);
  auto put = [&](const auto& v) {
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
  };
  if (f.version == 2) {
    std::vector<int8_t> w0_i8(f.w0.size());
    for (std::size_t i = 0; i < f.w0.size(); ++i) w0_i8[i] = static_cast<int8_t>(f.w0[i]);
    put(w0_i8);
  } else {
    put(f.w0);
  }
  put(f.b0);
  if (f.arch == 0) {
    put(f.w1);
    put(f.b1);
  } else {
    put(f.l1w);
    put(f.l1b);
    put(f.l2w);
    put(f.l2b);
    put(f.l3w);
    put(f.l3b);
  }
}

// Magnitudes chosen so accumulators and every layer land both inside and at
// the edges of their clamps.
Per2Flat random_per2(int arch, int ft, const std::array<uint8_t, 32>& layout, unsigned seed, int out_buckets = 8,
                     int version = 1) {
  std::mt19937 rng(seed);
  auto uni = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  auto unf = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };
  Per2Flat f;
  f.version = version;
  f.arch = arch;
  f.ft = ft;
  f.layout = layout;
  f.in_buckets = *std::max_element(layout.begin(), layout.end()) + 1;
  f.out_buckets = out_buckets;
  f.qa = version == 2 ? 127 : 255;
  f.shift = arch == 1 ? (version == 2 ? 7 : 9) : 0;
  f.w0.resize(static_cast<std::size_t>(f.in_buckets) * 768 * ft);
  const int w_lim = version == 2 ? 24 : 48;
  for (auto& w : f.w0) w = static_cast<int16_t>(uni(-w_lim, w_lim));
  f.b0.resize(ft);
  for (auto& b : f.b0) b = static_cast<int16_t>(version == 2 ? uni(-30, 100) : uni(-60, 200));
  if (arch == 0) {
    f.w1.resize(static_cast<std::size_t>(out_buckets) * 2 * ft);
    for (auto& w : f.w1) w = static_cast<int16_t>(uni(-127, 127));
    f.b1.resize(out_buckets);
    for (auto& b : f.b1) b = uni(-40000, 40000);
  } else {
    f.l1w.resize(static_cast<std::size_t>(out_buckets) * kL2 * ft);
    for (auto& w : f.l1w) w = static_cast<int8_t>(uni(-24, 24));
    for (int i = 0; i < 64; ++i) f.l1w[static_cast<std::size_t>(uni(0, static_cast<int>(f.l1w.size()) - 1))] = -128;
    f.l1b.resize(static_cast<std::size_t>(out_buckets) * kL2);
    for (auto& b : f.l1b) b = unf(-0.4f, 0.8f);
    f.l2w.resize(static_cast<std::size_t>(out_buckets) * kL3 * kL2);
    for (auto& w : f.l2w) w = unf(-0.9f, 0.9f);
    f.l2b.resize(static_cast<std::size_t>(out_buckets) * kL3);
    for (auto& b : f.l2b) b = unf(-0.3f, 0.5f);
    f.l3w.resize(static_cast<std::size_t>(out_buckets) * kL3);
    for (auto& w : f.l3w) w = unf(-1.5f, 1.5f);
    f.l3b.resize(out_buckets);
    for (auto& b : f.l3b) b = unf(-0.2f, 0.2f);
  }
  return f;
}

std::array<int, 64> bullet_expand(const std::array<uint8_t, 32>& layout) {
  // bullet: expanded[idx] = buckets[(idx / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][idx % 8]]
  static constexpr int kFold[8] = {0, 1, 2, 3, 3, 2, 1, 0};
  std::array<int, 64> e{};
  for (int idx = 0; idx < 64; ++idx) e[idx] = layout[(idx / 8) * 4 + kFold[idx % 8]];
  return e;
}

// bulletformat::ChessBoard + Chess768 + ChessBucketsMirrored, for one position:
// stm features first, ntm features second.
std::pair<std::vector<int>, std::vector<int>> bullet_features(const Position& pos, const std::array<uint8_t, 32>& layout) {
  const auto expanded = bullet_expand(layout);
  const Color stm = pos.side_to_move();
  auto rel = [&](Square s) { return stm == WHITE ? static_cast<int>(s) : (static_cast<int>(s) ^ 56); };
  const int ksq = rel(pos.king_square(stm));
  const int opp_ksq = rel(pos.king_square(~stm)) ^ 56;
  auto get = [&](int k) { return std::make_pair(k % 8 > 3 ? 7 : 0, 768 * expanded[k]); };
  const auto [stm_flip, stm_bucket] = get(ksq);
  const auto [ntm_flip, ntm_bucket] = get(opp_ksq);
  std::vector<int> s, n;
  for (int sq = 0; sq < 64; ++sq) {
    const Piece pc = pos.piece_on(static_cast<Square>(sq));
    if (pc == NO_PIECE) continue;
    const int c = color_of(pc) == stm ? 0 : 1;
    const int pt = 64 * static_cast<int>(type_of(pc));
    const int rsq = rel(static_cast<Square>(sq));
    const int f_stm = (c == 0 ? 0 : 384) + pt + rsq;
    const int f_ntm = (c == 0 ? 384 : 0) + pt + (rsq ^ 56);
    s.push_back(stm_bucket + (f_stm ^ stm_flip));
    n.push_back(ntm_bucket + (f_ntm ^ ntm_flip));
  }
  return {s, n};
}

std::vector<int> reference_acc(const Per2Flat& f, const std::vector<int>& features) {
  std::vector<int> acc(f.b0.begin(), f.b0.end());
  for (const int feat : features)
    for (int i = 0; i < f.ft; ++i) acc[i] += f.w0[static_cast<std::size_t>(feat) * f.ft + i];
  return acc;
}

int reference_eval(const Per2Flat& f, const std::vector<int>& us, const std::vector<int>& them, int pieces) {
  const int bucket = f.out_buckets > 1 ? (std::clamp(pieces, 2, 32) - 2) / 4 : 0;
  if (f.arch == 0) {
    int64_t sum = 0;
    for (int side = 0; side < 2; ++side) {
      const auto& a = side == 0 ? us : them;
      for (int i = 0; i < f.ft; ++i) {
        const int64_t x = std::clamp(a[i], 0, f.qa);
        sum += x * x * f.w1[static_cast<std::size_t>(bucket) * 2 * f.ft + side * f.ft + i];
      }
    }
    sum /= f.qa;
    sum += f.b1[bucket];
    return static_cast<int>(sum * f.scale / (static_cast<int64_t>(f.qa) * f.qb));
  }
  const int half = f.ft / 2;
  std::vector<int> act(f.ft);
  for (int side = 0; side < 2; ++side) {
    const auto& a = side == 0 ? us : them;
    for (int i = 0; i < half; ++i)
      act[side * half + i] =
          (std::clamp(a[i], 0, f.qa) * std::clamp(a[half + i], 0, f.qa) + (1 << (f.shift - 1))) >> f.shift;
  }
  const float dequant = static_cast<float>(static_cast<double>(1 << f.shift) / (static_cast<double>(f.qa) * f.qa * f.qb));
  float h1[kL2];
  for (int j = 0; j < kL2; ++j) {
    int32_t s = 0;
    for (int i = 0; i < f.ft; ++i) s += act[i] * f.l1w[(static_cast<std::size_t>(bucket) * kL2 + j) * f.ft + i];
    const float x = std::clamp(static_cast<float>(s) * dequant + f.l1b[bucket * kL2 + j], 0.0f, 1.0f);
    h1[j] = x * x;
  }
  float h2[kL3];
  for (int k = 0; k < kL3; ++k) h2[k] = f.l2b[bucket * kL3 + k];
  for (int j = 0; j < kL2; ++j)
    for (int k = 0; k < kL3; ++k) {
      const float p = f.l2w[(static_cast<std::size_t>(bucket) * kL3 + k) * kL2 + j] * h1[j];
      h2[k] = h2[k] + p;
    }
  float out = f.l3b[bucket];
  for (int k = 0; k < kL3; ++k) {
    const float x = std::clamp(h2[k], 0.0f, 1.0f);
    const float p = f.l3w[bucket * kL3 + k] * (x * x);
    out = out + p;
  }
  return static_cast<int>(out * static_cast<float>(f.scale));
}

// Checks the live accumulator and eval against the bullet-view reference.
void expect_matches_reference(const Nnue& nnue, const Position& pos, const Per2Flat& f, const char* where) {
  const auto [s, n] = bullet_features(pos, f.layout);
  const auto acc_s = reference_acc(f, s);
  const auto acc_n = reference_acc(f, n);
  const Color stm = pos.side_to_move();
  const auto& live = pos.nnue_acc();
  for (int i = 0; i < f.ft; ++i) {
    ASSERT_EQ(live.per1[stm][i], acc_s[i]) << where << " stm i=" << i << " fen " << pos.fen();
    ASSERT_EQ(live.per1[~stm][i], acc_n[i]) << where << " ntm i=" << i << " fen " << pos.fen();
  }
  ASSERT_EQ(live.piece_count, popcount(pos.occupied())) << where;
  ASSERT_EQ(nnue.evaluate(pos), reference_eval(f, acc_s, acc_n, popcount(pos.occupied()))) << where << " " << pos.fen();
}

const char* kWalkFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "8/8/3k4/8/8/4K3/8/8 w - - 0 1",
};

// Random legal walks with do/undo; every node is checked against the reference.
// Returns the number of positions checked.
long walk_and_check(Nnue& nnue, const Per2Flat& f, unsigned seed, int games, int plies) {
  std::mt19937 rng(seed);
  long checked = 0;
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  for (int g = 0; g < games; ++g) {
    pos.set_fen(kWalkFens[g % (sizeof(kWalkFens) / sizeof(kWalkFens[0]))]);
    expect_matches_reference(nnue, pos, f, "root");
    std::vector<StateInfo> states(plies);
    std::vector<Move> played;
    for (int ply = 0; ply < plies; ++ply) {
      MoveList list;
      generate_legal(pos, list);
      if (list.size == 0) break;
      // Prefer the moves that stress updates: king moves, castling, captures, promotions.
      std::vector<Move> special;
      for (int i = 0; i < list.size; ++i) {
        const Move m = list.moves[i];
        if (m.is_castle() || m.is_ep() || m.is_promotion() || m.is_capture() ||
            type_of(pos.piece_on(m.from())) == KING)
          special.push_back(m);
      }
      const Move m = (!special.empty() && (rng() & 1)) ? special[rng() % special.size()]
                                                       : list.moves[rng() % list.size];
      pos.do_move(m, states[ply]);
      played.push_back(m);
      expect_matches_reference(nnue, pos, f, "do");
      ++checked;
      if (::testing::Test::HasFatalFailure()) return checked;
      // Sometimes step back and forth to exercise undo.
      if (rng() % 5 == 0) {
        pos.undo_move(m, states[ply]);
        expect_matches_reference(nnue, pos, f, "undo");
        ++checked;
        pos.do_move(m, states[ply]);
      }
    }
    for (int i = static_cast<int>(played.size()) - 1; i >= 0; --i) {
      pos.undo_move(played[i], states[i]);
      expect_matches_reference(nnue, pos, f, "unwind");
      ++checked;
      if (::testing::Test::HasFatalFailure()) return checked;
    }
  }
  return checked;
}

std::filesystem::path temp_net(const char* name) { return std::filesystem::temp_directory_path() / name; }

class Per2Test : public ::testing::Test {
 protected:
  void SetUp() override {
    init_bitboards();
    Zobrist::init();
  }
};

}  // namespace

TEST_F(Per2Test, LayoutExpansionFollowsBullet) {
  std::array<uint8_t, 32> layout{};
  for (int i = 0; i < 32; ++i) layout[i] = static_cast<uint8_t>(i);
  const auto e = per2_expand_layout(layout);
  EXPECT_EQ(e[SQ_A1], 0);
  EXPECT_EQ(e[SQ_D1], 3);
  EXPECT_EQ(e[SQ_E1], 3);  // e-file mirrors onto d
  EXPECT_EQ(e[SQ_H1], 0);
  EXPECT_EQ(e[SQ_G2], 5);
  EXPECT_EQ(e[SQ_A8], 28);
  EXPECT_EQ(e[SQ_H8], 28);
  EXPECT_EQ(per2_mirror(WHITE, SQ_E1), 7);
  EXPECT_EQ(per2_mirror(WHITE, SQ_D1), 0);
  EXPECT_EQ(per2_mirror(BLACK, SQ_E8), 7);  // black's view keeps files
  EXPECT_EQ(per2_mirror(BLACK, SQ_C8), 0);
}

TEST_F(Per2Test, FeaturesMatchBulletViewForBothSidesToMove) {
  const Per2Flat f = random_per2(0, 64, kLayout10, 1);
  for (const char* fen : kWalkFens) {
    for (const char* stm : {" w ", " b "}) {
      std::string s(fen);
      const auto at = s.find(s.find(" w ") != std::string::npos ? " w " : " b ");
      s.replace(at, 3, stm);
      Position pos;
      try {
        pos.set_fen(s);
      } catch (...) {
        continue;  // side swap made the position illegal
      }
      const auto [bs, bn] = bullet_features(pos, f.layout);
      const auto expanded = per2_expand_layout(f.layout);
      std::multiset<int> es, en;
      const Color us = pos.side_to_move();
      for (const Color p : {us, ~us}) {
        const Square k = pos.king_square(p);
        const int oriented = p == WHITE ? static_cast<int>(k) : (static_cast<int>(k) ^ 56);
        const int bucket = expanded[oriented];
        const int mirror = per2_mirror(p, k);
        for (int sq = 0; sq < 64; ++sq) {
          const Piece pc = pos.piece_on(static_cast<Square>(sq));
          if (pc == NO_PIECE) continue;
          (p == us ? es : en).insert(per2_feature(p, bucket, mirror, pc, static_cast<Square>(sq)));
        }
      }
      EXPECT_EQ(es, std::multiset<int>(bs.begin(), bs.end())) << s;
      EXPECT_EQ(en, std::multiset<int>(bn.begin(), bn.end())) << s;
    }
  }
}

TEST_F(Per2Test, SimpleIncrementalMatchesBulletReference) {
  const Per2Flat f = random_per2(0, 128, kLayout10, 11);
  const auto path = temp_net("nsce_per2_simple.bin");
  write_per2(path, f);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  EXPECT_TRUE(nnue.uses_per1());
  EXPECT_TRUE(nnue.uses_per2());
  EXPECT_TRUE(nnue.king_moves_refresh());
  walk_and_check(nnue, f, 12, 21, 60);
  std::filesystem::remove(path);
}

TEST_F(Per2Test, LayeredIncrementalMatchesBulletReference) {
  const Per2Flat f = random_per2(1, 256, kLayout10, 21);
  const auto path = temp_net("nsce_per2_layered.bin");
  write_per2(path, f);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  walk_and_check(nnue, f, 22, 21, 60);
  std::filesystem::remove(path);
}

TEST_F(Per2Test, ThousandsOfRandomGamesStayExact) {
  // Volume run for item 7: 2000 random games of up to 120 plies per head, every
  // node and every undo checked against the bullet-view reference. A narrow net
  // keeps it fast; the wide nets below cover the kernels' block boundaries.
  std::array<uint8_t, 32> kb16{};
  for (int i = 0; i < 32; ++i) kb16[i] = static_cast<uint8_t>(i < 8 ? i : 8 + (i - 8) / 3);
  for (const int arch : {0, 1}) {
    const Per2Flat f = random_per2(arch, 64, kb16, 61 + arch);
    const auto path = temp_net("nsce_per2_volume.bin");
    write_per2(path, f);
    Nnue nnue;
    ASSERT_TRUE(nnue.load(path.string()));
    const long checked = walk_and_check(nnue, f, 62 + arch, 2000, 120);
    EXPECT_GT(checked, 2000L * 100) << "games ended too early to mean much";
    std::printf("[ volume   ] arch %d: 2000 games, %ld positions checked\n", arch, checked);
    std::filesystem::remove(path);
    if (::testing::Test::HasFatalFailure()) return;
  }
}

TEST_F(Per2Test, SingleBucketAndOneOutputStillMirror) {
  std::array<uint8_t, 32> one{};
  for (const int arch : {0, 1}) {
    const Per2Flat f = random_per2(arch, 64, one, 31 + arch, 1);
    const auto path = temp_net("nsce_per2_one.bin");
    write_per2(path, f);
    Nnue nnue;
    ASSERT_TRUE(nnue.load(path.string()));
    walk_and_check(nnue, f, 32, 7, 40);
    std::filesystem::remove(path);
  }
}

TEST_F(Per2Test, WideLayeredNetStaysExact) {
  const Per2Flat f = random_per2(1, NnueNet::kPer2MaxFt, kLayout10, 41);
  const auto path = temp_net("nsce_per2_wide.bin");
  write_per2(path, f);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  walk_and_check(nnue, f, 42, 3, 30);
  std::filesystem::remove(path);
}

TEST_F(Per2Test, WideSimpleNetSplitsTheSquareKernel) {
  // 2048 inputs with saturated activations and |w| = 127 would overflow one
  // int32 lane; the kernel must split the accumulator.
  Per2Flat f = random_per2(0, NnueNet::kPer2MaxFt, kLayout10, 51);
  std::fill(f.w0.begin(), f.w0.end(), int16_t{40});
  std::fill(f.b0.begin(), f.b0.end(), int16_t{255});
  std::fill(f.w1.begin(), f.w1.end(), int16_t{127});
  const auto path = temp_net("nsce_per2_widesimple.bin");
  write_per2(path, f);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  walk_and_check(nnue, f, 52, 2, 10);
  std::filesystem::remove(path);
}

TEST_F(Per2Test, ReloadInvalidatesTheRefreshCache) {
  const Per2Flat a = random_per2(1, 128, kLayout10, 61);
  const Per2Flat b = random_per2(1, 128, kLayout10, 62);
  const auto pa = temp_net("nsce_per2_a.bin");
  const auto pb = temp_net("nsce_per2_b.bin");
  write_per2(pa, a);
  write_per2(pb, b);
  Nnue nnue;
  Position pos;
  ASSERT_TRUE(nnue.load(pa.string()));
  pos.set_nnue(&nnue);
  pos.set_fen(kWalkFens[1]);
  expect_matches_reference(nnue, pos, a, "net a");
  ASSERT_TRUE(nnue.load(pb.string()));
  pos.set_fen(kWalkFens[1]);
  expect_matches_reference(nnue, pos, b, "net b, same position");
  // Copies carry the cache along and stay exact.
  Position copy = pos;
  MoveList list;
  generate_legal(copy, list);
  StateInfo st;
  copy.do_move(list.moves[0], st);
  expect_matches_reference(nnue, copy, b, "copy");
  std::filesystem::remove(pa);
  std::filesystem::remove(pb);
}

TEST_F(Per2Test, KingWalkAcrossEveryBucketAndMirror) {
  const Per2Flat f = random_per2(1, 128, kLayout10, 71);
  const auto path = temp_net("nsce_per2_kingwalk.bin");
  write_per2(path, f);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_fen("7k/8/8/8/8/8/8/K7 w - - 0 1");
  // Snake the white king over the board (every rank, both mirror halves);
  // black passes with null moves so it never blocks the path.
  std::vector<Square> path_sq;
  for (int r = 0; r < 8; ++r)
    for (int i = 0; i < 8; ++i) path_sq.push_back(make_square(r % 2 == 0 ? i : 7 - i, r));
  std::vector<StateInfo> states(128), nulls(128);
  std::vector<Move> played;
  for (std::size_t i = 1; i < path_sq.size(); ++i) {
    MoveList list;
    generate_legal(pos, list);
    Move want{};
    for (int k = 0; k < list.size; ++k)
      if (list.moves[k].from() == path_sq[i - 1] && list.moves[k].to() == path_sq[i]) want = list.moves[k];
    if (!want) break;  // reached the black king's zone
    pos.do_move(want, states[played.size()]);
    expect_matches_reference(nnue, pos, f, "white king");
    pos.do_null_move(nulls[played.size()]);
    played.push_back(want);
  }
  EXPECT_GE(played.size(), 50u);  // up to f7, next to the black king: every bucket
  for (int i = static_cast<int>(played.size()) - 1; i >= 0; --i) {
    pos.undo_null_move(nulls[i]);
    pos.undo_move(played[i], states[i]);
    expect_matches_reference(nnue, pos, f, "unwind");
  }
  std::filesystem::remove(path);
}

TEST_F(Per2Test, EvalAddsNoExtrasWhenTheyAreOff) {
  const Per2Flat f = random_per2(1, 128, kLayout10, 81);
  const auto path = temp_net("nsce_per2_eval.bin");
  write_per2(path, f);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_fen(kWalkFens[0]);
  EXPECT_EQ(evaluate_nnue(pos), nnue.evaluate(pos));
  EXPECT_EQ(applied_extras(pos), 0);
  std::filesystem::remove(path);
}

TEST_F(Per2Test, RejectsMalformedHeaders) {
  const Per2Flat good = random_per2(1, 64, kLayout10, 91);
  const auto path = temp_net("nsce_per2_bad.bin");
  {
    write_per2(path, good);
    Nnue nnue;
    EXPECT_TRUE(nnue.load(path.string()));
  }
  auto expect_reject = [&](Per2Flat f, const char* why) {
    write_per2(path, f);
    Nnue nnue;
    EXPECT_FALSE(nnue.load(path.string())) << why;
  };
  {
    Per2Flat f = good;
    f.version = 3;
    expect_reject(f, "version");
  }
  {
    Per2Flat f = random_per2(1, 64, kLayout10, 92, 8, 2);
    f.qa = 255;
    expect_reject(f, "v2 layered needs qa 127");
  }
  {
    Per2Flat f = random_per2(1, 64, kLayout10, 92, 8, 2);
    f.shift = 9;
    expect_reject(f, "v2 layered needs shift 7");
  }
  {
    Per2Flat f = good;
    f.qa = 254;
    expect_reject(f, "layered needs qa 255");
  }
  {
    Per2Flat f = good;
    f.shift = 8;
    expect_reject(f, "layered needs shift 9");
  }
  {
    Per2Flat f = good;
    f.layout[31] = 10;  // eleven buckets named, ten stored
    expect_reject(f, "layout");
  }
  {
    Per2Flat f = good;
    f.l3b.pop_back();
    expect_reject(f, "size");
  }
  {
    Per2Flat f = random_per2(0, 64, kLayout10, 92);
    f.ft = 96;  // not a multiple of 64
    expect_reject(f, "width");
  }
  {
    Per2Flat f = random_per2(0, 64, kLayout10, 93);
    f.out_buckets = 4;
    expect_reject(f, "out buckets");
  }
  std::filesystem::remove(path);
}

TEST_F(Per2Test, PairwiseKernelMatchesScalar) {
  std::mt19937 rng(101);
  for (const auto [qa, shift, expected_max] : std::array<std::tuple<int, int, int>, 2>{{{255, 9, 127}, {127, 7, 126}}}) {
    for (const int half : {32, 512, 1024}) {
      alignas(64) std::array<int16_t, 2 * NnueNet::kPer2MaxFt> acc{};
      for (int i = 0; i < 2 * half; ++i)
        acc[i] = static_cast<int16_t>(std::uniform_int_distribution<int>(-32768, 32767)(rng) >> (rng() % 8));
      acc[0] = static_cast<int16_t>(qa);
      acc[half] = static_cast<int16_t>(qa);  // the maximum product
      alignas(64) std::array<uint8_t, NnueNet::kPer2MaxFt> a{}, b{};
      per2_detail::pairwise_reference(acc.data(), a.data(), half, qa, shift);
      per2_detail::pairwise_fast(acc.data(), b.data(), half, qa, shift);
      EXPECT_EQ(a[0], expected_max);
      for (int i = 0; i < half; ++i) ASSERT_EQ(a[i], b[i]) << qa << "/" << shift << " " << half << " " << i;
    }
  }
}

TEST_F(Per2Test, Int8V2NetsStayExact) {
  for (const int arch : {0, 1}) {
    const Per2Flat f = random_per2(arch, 128, kLayout10, 141 + arch, 8, 2);
    const auto path = temp_net(arch == 0 ? "nsce_per2_v2_simple.bin" : "nsce_per2_v2_layered.bin");
    write_per2(path, f);
    Nnue nnue;
    ASSERT_TRUE(nnue.load(path.string()));
    ASSERT_TRUE(nnue.net().per2_i8);
    EXPECT_TRUE(nnue.net().per2_w0.empty());
    walk_and_check(nnue, f, 150 + arch, 4, 40);
    std::filesystem::remove(path);
  }
}

TEST_F(Per2Test, SparseL1KernelMatchesScalar) {
  std::mt19937 rng(111);
  for (const int n : {64, 1536, NnueNet::kPer2MaxFt}) {
    for (const int density : {0, 3, 50, 100}) {
      alignas(64) std::array<uint8_t, NnueNet::kPer2MaxFt> in{};
      for (int i = 0; i < n; ++i)
        in[i] = static_cast<int>(rng() % 100) < density ? static_cast<uint8_t>(rng() % 128) : 0;
      in[static_cast<std::size_t>(std::clamp(n, 1, NnueNet::kPer2MaxFt)) - 1] = 127;
      std::vector<int8_t> w(static_cast<std::size_t>(n) * kL2);
      for (auto& x : w) x = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
      int32_t a[kL2], b[kL2], c[kL2];
      per2_detail::l1_reference(in.data(), n, w.data(), a);
      per2_detail::l1_fast(in.data(), n, w.data(), b);
      per2_detail::l1_pairs(in.data(), n, w.data(), c);
      for (int j = 0; j < kL2; ++j) {
        ASSERT_EQ(a[j], b[j]) << n << " " << density << " " << j;
        ASSERT_EQ(a[j], c[j]) << "pairs " << n << " " << density << " " << j;
      }
    }
  }
}

TEST_F(Per2Test, SquareKernelMatchesScalarAtFullWidth) {
  alignas(64) std::array<int16_t, NnueNet::kPer2MaxFt> acc{};
  std::vector<int16_t> w(NnueNet::kPer2MaxFt);
  std::mt19937 rng(121);
  for (int trial = 0; trial < 3; ++trial) {
    for (int i = 0; i < NnueNet::kPer2MaxFt; ++i) {
      acc[i] = trial == 0 ? int16_t{300} : static_cast<int16_t>(static_cast<int>(rng() % 700) - 200);
      w[i] = trial == 0 ? int16_t{127} : static_cast<int16_t>(static_cast<int>(rng() % 255) - 127);
    }
    EXPECT_EQ(per2_detail::screlu_reference(acc.data(), w.data(), NnueNet::kPer2MaxFt, 255),
              per2_detail::screlu_fast(acc.data(), w.data(), NnueNet::kPer2MaxFt, 255))
        << trial;
  }
}

TEST_F(Per2Test, LazyMultiPlySkipMatchesReference) {
  const Per2Flat flat = random_per2(1, 128, kLayout10, 131);
  const auto path = temp_net("nsce_per2_lazy_skip.bin");
  write_per2(path, flat);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  std::filesystem::remove(path);

  const char* fens[] = {
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
  };
  std::mt19937 rng(1337);
  for (const char* fen : fens) {
    Position pos;
    pos.set_nnue(&nnue);
    pos.set_fen(fen);
    std::vector<Move> played;
    std::vector<StateInfo> states(64);
    for (int step = 0; step < 200; ++step) {
      // Descend 1..6 plies without calling evaluate() on intermediate nodes.
      const int burst = 1 + static_cast<int>(rng() % 6);
      for (int b = 0; b < burst && played.size() < 40; ++b) {
        MoveList list;
        generate_legal(pos, list);
        if (list.size == 0) break;
        const Move m = list.moves[rng() % list.size];
        pos.do_move(m, states[played.size()]);
        played.push_back(m);
      }
      // Materialize only at the leaf (skipping intermediate plies).
      expect_matches_reference(nnue, pos, flat, "lazy_leaf");
      // Unwind a random number of plies and occasionally evaluate mid-stack.
      const int unwind = std::min<int>(static_cast<int>(played.size()), 1 + static_cast<int>(rng() % 6));
      for (int u = 0; u < unwind; ++u) {
        const Move m = played.back();
        played.pop_back();
        pos.undo_move(m, states[played.size()]);
        if (rng() % 3 == 0) expect_matches_reference(nnue, pos, flat, "lazy_unwind");
      }
    }
    while (!played.empty()) {
      const Move m = played.back();
      played.pop_back();
      pos.undo_move(m, states[played.size()]);
    }
    expect_matches_reference(nnue, pos, flat, "lazy_root");
  }
}

TEST_F(Per2Test, LoadFromMemoryMatchesFile) {
  const Per2Flat flat = random_per2(1, 128, kLayout10, 99);
  const auto path = temp_net("nsce_per2_mem_test.bin");
  write_per2(path, flat);
  std::ifstream in(path, std::ios::binary);
  ASSERT_TRUE(in.good());
  const std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::filesystem::remove(path);

  Nnue nnue;
  ASSERT_FALSE(nnue.load_from_memory(nullptr, 0));
  ASSERT_FALSE(nnue.load_from_memory(raw.data(), raw.size() - 1));
  ASSERT_TRUE(nnue.load_from_memory(raw.data(), raw.size()));
  Position pos;
  pos.set_nnue(&nnue);
  for (const char* fen : kWalkFens) {
    pos.set_fen(fen);
    expect_matches_reference(nnue, pos, flat, "mem");
  }
}

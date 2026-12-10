#include "nsce/board.hpp"
#include "nsce/context.hpp"
#include "nsce/nnue.hpp"
#include "nsce/movegen.hpp"
#include "nsce/zobrist.hpp"
#include "nsce/bitboard.hpp"
#include "nsce/eval.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace nsce;

static void write_per1_net(const std::filesystem::path& path, const std::vector<int16_t>& w0,
                           const std::array<int16_t, NnueNet::kPer1Hidden>& b0,
                           const std::array<int32_t, NnueNet::kPer1Buckets>& l3b = {},
                           bool pattern_mlp = false) {
  std::ofstream out(path, std::ios::binary);
  out.write("NSCEPER1", 8);
  int32_t hdr[] = {NnueNet::kPer1Hidden, NnueNet::kFeatures, NnueNet::kPer1Buckets,
                   NnueNet::kPer1L2,     NnueNet::kPer1L3,   NnueNet::kPer1QA,
                   NnueNet::kPer1QB,     NnueNet::kPer1Scale};
  out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(w0.data()), static_cast<std::streamsize>(w0.size() * 2));
  out.write(reinterpret_cast<const char*>(b0.data()), sizeof(b0));
  auto fill16 = [&](std::size_t n) {
    std::vector<int16_t> v(n, 0);
    if (pattern_mlp)
      for (std::size_t i = 0; i < n; ++i)
        v[i] = static_cast<int16_t>(((static_cast<int>(i) % 41) * 400) - 8000);
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * 2));
  };
  auto fill32 = [&](std::size_t n) {
    std::vector<int32_t> v(n, 0);
    if (pattern_mlp)
      for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i % 7) - 3;
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * 4));
  };
  fill16(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L2 * NnueNet::kPer1Hidden);
  fill32(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L2);
  fill16(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3 * NnueNet::kPer1L2Act);
  fill32(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3);
  fill16(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3Act);
  out.write(reinterpret_cast<const char*>(l3b.data()), sizeof(l3b));
}

static void write_per1_layers(const std::filesystem::path& path, const std::vector<int16_t>& w0,
                              const std::array<int16_t, NnueNet::kPer1Hidden>& b0,
                              const std::vector<int16_t>& l1w, const std::vector<int32_t>& l1b,
                              const std::vector<int16_t>& l2w, const std::vector<int32_t>& l2b,
                              const std::vector<int16_t>& l3w,
                              const std::array<int32_t, NnueNet::kPer1Buckets>& l3b) {
  std::ofstream out(path, std::ios::binary);
  out.write("NSCEPER1", 8);
  int32_t hdr[] = {NnueNet::kPer1Hidden, NnueNet::kFeatures, NnueNet::kPer1Buckets,
                   NnueNet::kPer1L2,     NnueNet::kPer1L3,   NnueNet::kPer1QA,
                   NnueNet::kPer1QB,     NnueNet::kPer1Scale};
  out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(w0.data()), static_cast<std::streamsize>(w0.size() * 2));
  out.write(reinterpret_cast<const char*>(b0.data()), sizeof(b0));
  out.write(reinterpret_cast<const char*>(l1w.data()), static_cast<std::streamsize>(l1w.size() * 2));
  out.write(reinterpret_cast<const char*>(l1b.data()), static_cast<std::streamsize>(l1b.size() * 4));
  out.write(reinterpret_cast<const char*>(l2w.data()), static_cast<std::streamsize>(l2w.size() * 2));
  out.write(reinterpret_cast<const char*>(l2b.data()), static_cast<std::streamsize>(l2b.size() * 4));
  out.write(reinterpret_cast<const char*>(l3w.data()), static_cast<std::streamsize>(l3w.size() * 2));
  out.write(reinterpret_cast<const char*>(l3b.data()), sizeof(l3b));
}

TEST(NnueTest, IncrementalMatchesRefresh) {
  init_bitboards();
  Zobrist::init();
  ASSERT_TRUE(Nnue::instance().load_default_from_hce());

  Position pos;
  pos.set_startpos();
  NnueAccumulator refreshed;
  Nnue::instance().refresh(pos, refreshed);
  for (int h = 0; h < NnueNet::kHidden; ++h) {
    EXPECT_EQ(pos.nnue_acc().v[h], refreshed.v[h]) << "h=" << h;
  }

  MoveList list;
  generate_legal(pos, list);
  ASSERT_GT(list.size, 0);
  StateInfo st;
  pos.do_move(list.moves[0], st);
  Nnue::instance().refresh(pos, refreshed);
  for (int h = 0; h < NnueNet::kHidden; ++h) {
    EXPECT_EQ(pos.nnue_acc().v[h], refreshed.v[h]) << "after move h=" << h;
  }
  pos.undo_move(list.moves[0], st);
  Nnue::instance().refresh(pos, refreshed);
  for (int h = 0; h < NnueNet::kHidden; ++h) {
    EXPECT_EQ(pos.nnue_acc().v[h], refreshed.v[h]) << "after undo h=" << h;
  }
}

TEST(NnueTest, IncrementalAccumulatorSurvivesAQuietAndTacticalSequence) {
  init_bitboards();
  Zobrist::init();
  ASSERT_TRUE(Nnue::instance().load_default_from_hce());
  Position pos;
  pos.set_startpos();
  std::vector<Move> moves;
  std::vector<StateInfo> states;
  for (int ply = 0; ply < 32; ++ply) {
    MoveList legal;
    generate_legal(pos, legal);
    ASSERT_GT(legal.size, 0);
    Move move = legal.moves[(ply * 11 + 3) % legal.size];
    moves.push_back(move);
    states.emplace_back();
    pos.do_move(move, states.back());
    NnueAccumulator refreshed;
    Nnue::instance().refresh(pos, refreshed);
    EXPECT_EQ(pos.nnue_acc().v, refreshed.v) << "after ply " << ply;
    EXPECT_EQ(pos.nnue_acc().half[BLACK], refreshed.half[BLACK]) << "flipped, after ply " << ply;
  }
  for (int ply = static_cast<int>(moves.size()) - 1; ply >= 0; --ply) {
    pos.undo_move(moves[ply], states[ply]);
    NnueAccumulator refreshed;
    Nnue::instance().refresh(pos, refreshed);
    EXPECT_EQ(pos.nnue_acc().v, refreshed.v) << "after undo ply " << ply;
    EXPECT_EQ(pos.nnue_acc().half[BLACK], refreshed.half[BLACK]) << "flipped, after undo ply " << ply;
  }
}

TEST(NnueTest, EvalFinite) {
  init_bitboards();
  Zobrist::init();
  Nnue::instance().load_default_from_hce();
  Position pos;
  pos.set_startpos();
  int e = evaluate(pos);
  EXPECT_GT(e, -5000);
  EXPECT_LT(e, 5000);
  pos.set_use_extras(false);
  EXPECT_EQ(evaluate(pos), Nnue::instance().evaluate(pos));
  pos.set_use_extras(true);
  EXPECT_NE(evaluate(pos), Nnue::instance().evaluate(pos));
}

// Each pair is the same position with colours swapped and the board flipped.
// The side to move must get the same score in both.
TEST(NnueTest, OneSidedNetScoresColourFlippedPositionsEqually) {
  init_bitboards();
  Zobrist::init();
  ASSERT_TRUE(Nnue::instance().load_default_from_hce());
  const char* pairs[][2] = {
      {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
       "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"},
      {"8/5pk1/6p1/8/8/6P1/5PK1/3R4 w - - 0 40", "3r4/5pk1/6p1/8/8/6P1/5PK1/8 b - - 0 40"},
      {"8/5pk1/6p1/8/8/6P1/5PK1/3R4 b - - 0 40", "3r4/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40"},
      {"r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 4 4",
       "rnbqk2r/pppp1ppp/8/2b1p3/2B1P3/2N5/PPPP1PPP/R1BQK1NR b KQkq - 4 4"},
  };
  for (const auto& pair : pairs) {
    Position a;
    Position b;
    a.set_fen(pair[0]);
    b.set_fen(pair[1]);
    EXPECT_EQ(Nnue::instance().evaluate(a), Nnue::instance().evaluate(b)) << pair[0];
    EXPECT_EQ(evaluate(a), evaluate(b)) << pair[0];
  }
}

// One pass of this net is a sum of ReLUs with positive output weights, so it
// floors near zero. The side that is a queen or a rook down must see it.
TEST(NnueTest, OneSidedNetSeesMaterialDeficitForEitherColour) {
  init_bitboards();
  Zobrist::init();
  ASSERT_TRUE(Nnue::instance().load_default_from_hce());
  Position pos;
  pos.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1");
  EXPECT_LT(Nnue::instance().evaluate(pos), -700);
  pos.set_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  EXPECT_GT(Nnue::instance().evaluate(pos), 700);
  pos.set_fen("3r4/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40");
  EXPECT_LT(Nnue::instance().evaluate(pos), -350);
}

TEST(NnueTest, InternalNetworkSerializationReconstructsExactly) {
  init_bitboards();
  Zobrist::init();
  ASSERT_TRUE(Nnue::instance().load_default_from_hce());
  Position pos;
  pos.set_startpos();
  const std::string fen = pos.fen();
  const int expected = Nnue::instance().evaluate(pos);
  auto path = std::filesystem::temp_directory_path() / "nsce_internal_roundtrip.bin";
  {
    const NnueNet& net = Nnue::instance().net();
    std::ofstream out(path, std::ios::binary);
    out.write("NSCENNUE", 8);
    int32_t features = NnueNet::kFeatures;
    int32_t hidden = NnueNet::kHidden;
    out.write(reinterpret_cast<const char*>(&features), sizeof(features));
    out.write(reinterpret_cast<const char*>(&hidden), sizeof(hidden));
    out.write(reinterpret_cast<const char*>(net.w0.data()), sizeof(net.w0));
    out.write(reinterpret_cast<const char*>(net.b0.data()), sizeof(net.b0));
    out.write(reinterpret_cast<const char*>(net.w1.data()), sizeof(net.w1));
    out.write(reinterpret_cast<const char*>(&net.b1), sizeof(net.b1));
  }
  ASSERT_TRUE(Nnue::instance().load(path.string()));
  pos.set_fen(fen);
  EXPECT_EQ(Nnue::instance().evaluate(pos), expected);
  std::filesystem::remove(path);
}

TEST(NnueTest, PositionCanUseIndependentEngineContext) {
  init_bitboards();
  Zobrist::init();
  EngineContext first;
  EngineContext second;
  ASSERT_TRUE(first.nnue.load_default_from_hce());
  ASSERT_TRUE(second.nnue.load_default_from_hce());

  Position a;
  Position b;
  a.set_nnue(&first.nnue);
  b.set_nnue(&second.nnue);
  a.set_startpos();
  b.set_startpos();
  EXPECT_EQ(a.nnue().net().loaded, b.nnue().net().loaded);
  EXPECT_EQ(evaluate(a), evaluate(b));
}

TEST(NnueTest, LoadsHalfKpAndKeepsKingMoveAccumulatorIncremental) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_halfkp_test.bin";
  {
    std::ofstream out(path, std::ios::binary);
    out.write("NSCEHFKP", 8);
    int32_t features = NnueNet::kHalfKpFeatures;
    int32_t hidden = NnueNet::kHidden;
    out.write(reinterpret_cast<const char*>(&features), sizeof(features));
    out.write(reinterpret_cast<const char*>(&hidden), sizeof(hidden));
    std::vector<int16_t> zeros(static_cast<std::size_t>(NnueNet::kHalfKpFeatures) * NnueNet::kHidden);
    out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size() * 2));
    std::array<int16_t, NnueNet::kHidden> bias{};
    bias.fill(64);
    out.write(reinterpret_cast<const char*>(bias.data()), static_cast<std::streamsize>(bias.size() * 2));
    std::array<int16_t, 2 * NnueNet::kHidden> output{};
    out.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size() * 2));
    int32_t output_bias = 0;
    out.write(reinterpret_cast<const char*>(&output_bias), sizeof(output_bias));
  }

  ASSERT_TRUE(Nnue::instance().load(path.string()));
  ASSERT_TRUE(Nnue::instance().uses_king_buckets());
  Position pos;
  pos.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  Move king_move = Move::make(SQ_E1, SQ_D1);
  StateInfo state;
  pos.do_move(king_move, state);
  NnueAccumulator refreshed;
  Nnue::instance().refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().half, refreshed.half);
  EXPECT_EQ(pos.nnue_acc().king_bucket, refreshed.king_bucket);
  pos.undo_move(king_move, state);
  Nnue::instance().refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().half, refreshed.half);
  EXPECT_EQ(pos.nnue_acc().king_bucket, refreshed.king_bucket);
  std::filesystem::remove(path);
}

TEST(NnueTest, KatKingBucketsMirrorAFileOntoHFile) {
  int mirror = 0;
  EXPECT_EQ(kat_king_bucket(WHITE, SQ_E1, mirror), 0);
  EXPECT_EQ(mirror, 0);
  EXPECT_EQ(kat_king_bucket(WHITE, SQ_D1, mirror), 0);
  EXPECT_EQ(mirror, 7);
  EXPECT_EQ(kat_king_bucket(WHITE, SQ_H1, mirror), 3);
  EXPECT_EQ(mirror, 0);
  EXPECT_EQ(kat_king_bucket(WHITE, SQ_A1, mirror), 3);
  EXPECT_EQ(mirror, 7);
  EXPECT_EQ(kat_king_bucket(BLACK, SQ_E8, mirror), 0);
  EXPECT_EQ(mirror, 0);
}

TEST(NnueTest, KatThreatsCountAttackedPawnsAndKings) {
  init_bitboards();
  Zobrist::init();
  Position pos;
  pos.set_fen("4k3/8/8/8/8/8/4p3/3K4 w - - 0 1");
  int threats[NnueNet::kThreatDim]{};
  kat_threats(pos, WHITE, threats);
  EXPECT_EQ(threats[KING], 1);
  EXPECT_EQ(threats[6 + PAWN], 1);
  EXPECT_EQ(threats[PAWN], 0);
}

TEST(NnueTest, LoadsKatAndKeepsMirroredKingMoveIncremental) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_kat_test.bin";
  {
    std::ofstream out(path, std::ios::binary);
    out.write("NSCEKAT1", 8);
    int32_t features = NnueNet::kKatFeatures;
    int32_t hidden = NnueNet::kHidden;
    int32_t threat_dim = NnueNet::kThreatDim;
    out.write(reinterpret_cast<const char*>(&features), sizeof(features));
    out.write(reinterpret_cast<const char*>(&hidden), sizeof(hidden));
    out.write(reinterpret_cast<const char*>(&threat_dim), sizeof(threat_dim));
    std::vector<int16_t> zeros(static_cast<std::size_t>(NnueNet::kKatFeatures) * NnueNet::kHidden);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size() * 2));
    std::array<int16_t, NnueNet::kHidden> bias{};
    bias.fill(64);
    out.write(reinterpret_cast<const char*>(bias.data()), static_cast<std::streamsize>(bias.size() * 2));
    std::array<int16_t, 2 * NnueNet::kHidden> output{};
    out.write(reinterpret_cast<const char*>(output.data()),
              static_cast<std::streamsize>(output.size() * 2));
    std::array<int16_t, NnueNet::kThreatDim> threats{};
    threats[6 + PAWN] = static_cast<int16_t>(NnueNet::kWeightScale);
    out.write(reinterpret_cast<const char*>(threats.data()),
              static_cast<std::streamsize>(threats.size() * 2));
    int32_t output_bias = 0;
    out.write(reinterpret_cast<const char*>(&output_bias), sizeof(output_bias));
  }

  ASSERT_TRUE(Nnue::instance().load(path.string()));
  ASSERT_TRUE(Nnue::instance().uses_kat());
  ASSERT_TRUE(Nnue::instance().uses_king_buckets());

  Position pos;
  pos.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  EXPECT_EQ(Nnue::instance().evaluate(pos), 0);

  pos.set_fen("4k3/8/8/8/8/8/4p3/3K4 w - - 0 1");
  EXPECT_EQ(Nnue::instance().evaluate(pos), 1);
  const int cached_before = Nnue::instance().evaluate(pos);
  Move king_move_for_cache = Move::make(SQ_D1, SQ_E1);
  StateInfo cache_state;
  pos.do_move(king_move_for_cache, cache_state);
  const int cached_after = Nnue::instance().evaluate(pos);
  Position refreshed_position = pos;
  refreshed_position.set_nnue(&Nnue::instance());
  EXPECT_EQ(cached_after, Nnue::instance().evaluate(refreshed_position));
  pos.undo_move(king_move_for_cache, cache_state);
  EXPECT_EQ(Nnue::instance().evaluate(pos), cached_before);

  Move king_move = Move::make(SQ_E1, SQ_D1);
  pos.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  StateInfo state;
  pos.do_move(king_move, state);
  NnueAccumulator refreshed;
  Nnue::instance().refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().half, refreshed.half);
  EXPECT_EQ(pos.nnue_acc().king_bucket, refreshed.king_bucket);
  EXPECT_EQ(pos.nnue_acc().mirror, refreshed.mirror);
  pos.undo_move(king_move, state);
  Nnue::instance().refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().half, refreshed.half);
  EXPECT_EQ(pos.nnue_acc().king_bucket, refreshed.king_bucket);
  EXPECT_EQ(pos.nnue_acc().mirror, refreshed.mirror);

  // King-bucket nets must not receive the classical extras residual.
  Nnue::instance().load_default_from_hce();
  pos.set_startpos();
  const int hce = evaluate(pos);
  ASSERT_TRUE(Nnue::instance().load(path.string()));
  pos.set_startpos();
  EXPECT_EQ(evaluate(pos), Nnue::instance().evaluate(pos));
  EXPECT_NE(hce, evaluate(pos));
  std::filesystem::remove(path);
}

TEST(NnueTest, LoadDoesNotForceEnabledAndFailedLoadLeavesNet) {
  init_bitboards();
  Zobrist::init();
  Nnue nnue;
  nnue.set_enabled(false);
  ASSERT_TRUE(nnue.load_default_from_hce());
  EXPECT_FALSE(nnue.is_enabled());

  nnue.set_enabled(true);
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_startpos();
  const int before = nnue.evaluate(pos);

  EXPECT_FALSE(nnue.load("/no/such/nsce-eval.bin"));
  EXPECT_TRUE(nnue.is_enabled());
  EXPECT_EQ(nnue.evaluate(pos), before);

  nnue.set_enabled(false);
  ASSERT_TRUE(nnue.load_default_from_hce());
  EXPECT_FALSE(nnue.is_enabled());
}

TEST(NnueTest, Per1LoadAndIncrementalMatchesRefresh) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_synth.bin";
  {
    std::vector<int16_t> w0(static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1Hidden, 0);
    for (int h = 0; h < NnueNet::kPer1Hidden; ++h) w0[h] = 1;
    write_per1_net(path, w0, {});
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  EXPECT_TRUE(nnue.uses_per1());
  EXPECT_FALSE(nnue.uses_king_buckets());
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_startpos();
  NnueAccumulator refreshed;
  nnue.refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1);
  EXPECT_EQ(pos.nnue_acc().piece_count, 32);
  MoveList list;
  generate_legal(pos, list);
  ASSERT_GT(list.size, 0);
  StateInfo st;
  pos.do_move(list.moves[0], st);
  nnue.refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1);
  const int score = nnue.evaluate(pos);
  EXPECT_EQ(score, nnue.evaluate(refreshed, pos.side_to_move()));
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1IncrementalSurvivesCapturesAndUndo) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_inc.bin";
  {
    std::vector<int16_t> w0(static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1Hidden);
    for (std::size_t i = 0; i < w0.size(); ++i)
      w0[i] = static_cast<int16_t>((static_cast<int>(i) % 7) - 3);
    std::array<int16_t, NnueNet::kPer1Hidden> b0{};
    for (int h = 0; h < NnueNet::kPer1Hidden; ++h) b0[h] = static_cast<int16_t>(h % 5);
    write_per1_net(path, w0, b0);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_startpos();
  std::vector<Move> moves;
  std::vector<StateInfo> states;
  NnueAccumulator refreshed;
  auto check = [&](const char* tag) {
    nnue.refresh(pos, refreshed);
    EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1) << tag;
    EXPECT_EQ(pos.nnue_acc().piece_count, refreshed.piece_count) << tag;
    EXPECT_EQ(nnue.evaluate(pos), nnue.evaluate(refreshed, pos.side_to_move())) << tag;
  };
  check("start");
  for (int ply = 0; ply < 48; ++ply) {
    MoveList legal;
    generate_legal(pos, legal);
    if (legal.size == 0) break;
    Move move = legal.moves[(ply * 13 + 7) % legal.size];
    moves.push_back(move);
    states.emplace_back();
    pos.do_move(move, states.back());
    check("after ply");
  }
  for (int ply = static_cast<int>(moves.size()) - 1; ply >= 0; --ply) {
    pos.undo_move(moves[ply], states[ply]);
    check("undo");
  }
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1BiasMatchesBulletScale) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_bias.bin";
  {
    std::array<int32_t, NnueNet::kPer1Buckets> l3b{};
    l3b[7] = NnueNet::kPer1QA * NnueNet::kPer1QB;
    write_per1_net(path, std::vector<int16_t>(static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1Hidden, 0),
                   {}, l3b);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_startpos();
  EXPECT_EQ(nnue.evaluate(pos), NnueNet::kPer1Scale);
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1EvaluateMatchesIndependentPairAct) {
  init_bitboards();
  Zobrist::init();
    auto path = std::filesystem::temp_directory_path() / "nsce_per1_pairact.bin";
  {
    std::vector<int16_t> w0(static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1Hidden);
    for (std::size_t i = 0; i < w0.size(); ++i)
      w0[i] = static_cast<int16_t>((static_cast<int>(i) % 51) - 25);
    std::array<int16_t, NnueNet::kPer1Hidden> b0{};
    for (int h = 0; h < NnueNet::kPer1Hidden; ++h) b0[h] = static_cast<int16_t>((h % 17) * 20 - 80);
    write_per1_net(path, w0, b0, {}, true);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_startpos();
  auto expected = [&](const NnueAccumulator& acc, Color stm) {
    const NnueNet& net = nnue.net();
    const int bucket = per1_output_bucket(acc.piece_count);
    const int qa = net.per1_qa;
    const int qb = net.per1_qb;
    const int half = NnueNet::kPer1Hidden / 2;
    std::array<int32_t, NnueNet::kPer1Hidden> pair{};
    auto fill = [&](const int16_t* a, int off) {
      for (int i = 0; i < half; ++i) {
        const int x0 = std::clamp(static_cast<int>(a[i]), 0, qa);
        const int x1 = std::clamp(static_cast<int>(a[half + i]), 0, qa);
        pair[off + i] = x0 * x1 / qa;
      }
    };
    fill(acc.per1[stm].data(), 0);
    fill(acc.per1[~stm].data(), half);
    std::array<int64_t, NnueNet::kPer1L2> h2pre{};
    for (int j = 0; j < NnueNet::kPer1L2; ++j) {
      int64_t s = 0;
      for (int i = 0; i < NnueNet::kPer1Hidden; ++i)
        s += static_cast<int64_t>(pair[i]) * net.per1_l1w[bucket][j][i];
      s += net.per1_l1b[bucket][j];
      h2pre[j] = s;
    }
    std::array<int32_t, NnueNet::kPer1L2Act> h2{};
    for (int j = 0; j < NnueNet::kPer1L2; ++j) {
      const int x = std::clamp(static_cast<int>(h2pre[j] / qb), 0, qa);
      h2[j] = x;
      h2[NnueNet::kPer1L2 + j] = x * x / qa;
    }
    const int64_t skip = (static_cast<int64_t>(h2[NnueNet::kPer1L2 - 2]) -
                          static_cast<int64_t>(h2[NnueNet::kPer1L2 - 1])) *
                         qb;
    std::array<int64_t, NnueNet::kPer1L3> h3pre{};
    for (int j = 0; j < NnueNet::kPer1L3; ++j) {
      int64_t s = 0;
      for (int i = 0; i < NnueNet::kPer1L2Act; ++i)
        s += static_cast<int64_t>(h2[i]) * net.per1_l2w[bucket][j][i];
      s += net.per1_l2b[bucket][j];
      h3pre[j] = s;
    }
    std::array<int32_t, NnueNet::kPer1L3Act> h3{};
    for (int j = 0; j < NnueNet::kPer1L3; ++j) {
      const int x = std::clamp(static_cast<int>(h3pre[j] / qb), 0, qa);
      h3[j] = x;
      h3[NnueNet::kPer1L3 + j] = x * x / qa;
    }
    int64_t sum = 0;
    for (int i = 0; i < NnueNet::kPer1L3Act; ++i)
      sum += static_cast<int64_t>(h3[i]) * net.per1_l3w[bucket][i];
    sum += net.per1_l3b[bucket];
    sum += skip;
    return static_cast<int>(sum * net.per1_scale / (static_cast<int64_t>(qa) * qb));
  };
  EXPECT_EQ(nnue.evaluate(pos), expected(pos.nnue_acc(), pos.side_to_move()));
  MoveList legal;
  generate_legal(pos, legal);
  ASSERT_GT(legal.size, 0);
  StateInfo st;
  pos.do_move(legal.moves[0], st);
  EXPECT_EQ(nnue.evaluate(pos), expected(pos.nnue_acc(), pos.side_to_move()));
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1MlpUnitWeightChainIsEvalScale) {
  // FT bias puts the pairwise product of input 0 at 1. A weight of QB on that
  // input is a float weight of 1, so each affine emits 1 and the output is
  // eval_scale centipawns. Dividing the dot by QA before the bias yields 0.
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_unit_chain.bin";
  const int qa = NnueNet::kPer1QA;
  const int qb = NnueNet::kPer1QB;
  const int hidden = NnueNet::kPer1Hidden;
  const int half = hidden / 2;
  std::vector<int16_t> w0(static_cast<std::size_t>(NnueNet::kFeatures) * hidden, 0);
  std::array<int16_t, NnueNet::kPer1Hidden> b0{};
  b0[0] = static_cast<int16_t>(qa);
  b0[half] = static_cast<int16_t>(qa);
  std::vector<int16_t> l1w(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L2 * hidden, 0);
  std::vector<int32_t> l1b(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L2, 0);
  std::vector<int16_t> l2w(
      static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3 * NnueNet::kPer1L2Act, 0);
  std::vector<int32_t> l2b(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3, 0);
  std::vector<int16_t> l3w(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3Act, 0);
  std::array<int32_t, NnueNet::kPer1Buckets> l3b{};
  for (int b = 0; b < NnueNet::kPer1Buckets; ++b) {
    l1w[(static_cast<std::size_t>(b) * NnueNet::kPer1L2) * hidden] = static_cast<int16_t>(qb);
    l2w[(static_cast<std::size_t>(b) * NnueNet::kPer1L3) * NnueNet::kPer1L2Act] = static_cast<int16_t>(qb);
    l3w[static_cast<std::size_t>(b) * NnueNet::kPer1L3Act] = static_cast<int16_t>(qb);
  }
  write_per1_layers(path, w0, b0, l1w, l1b, l2w, l2b, l3w, l3b);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_startpos();
  EXPECT_EQ(nnue.evaluate(pos), NnueNet::kPer1Scale);
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1MlpOutputAddsWeightToBiasBeforeDequant) {
  // Hidden layers are bias-saturated, so both scale formulas agree on them.
  // One output weight of 0.5 plus a bias of 0.5 is 1.0, so eval_scale cp.
  // Dividing only the dot by QA reports about half of that.
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_output_mix.bin";
  const int qa = NnueNet::kPer1QA;
  const int qb = NnueNet::kPer1QB;
  const int hidden = NnueNet::kPer1Hidden;
  const int32_t unit = qa * qb;
  std::vector<int16_t> w0(static_cast<std::size_t>(NnueNet::kFeatures) * hidden, 0);
  std::array<int16_t, NnueNet::kPer1Hidden> b0{};
  std::vector<int16_t> l1w(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L2 * hidden, 0);
  std::vector<int32_t> l1b(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L2, unit);
  std::vector<int16_t> l2w(
      static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3 * NnueNet::kPer1L2Act, 0);
  std::vector<int32_t> l2b(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3, unit);
  std::vector<int16_t> l3w(static_cast<std::size_t>(NnueNet::kPer1Buckets) * NnueNet::kPer1L3Act, 0);
  std::array<int32_t, NnueNet::kPer1Buckets> l3b{};
  for (int b = 0; b < NnueNet::kPer1Buckets; ++b) {
    l3w[static_cast<std::size_t>(b) * NnueNet::kPer1L3Act] = static_cast<int16_t>(qb / 2);
    l3b[b] = unit / 2;
  }
  write_per1_layers(path, w0, b0, l1w, l1b, l2w, l2b, l3w, l3b);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_startpos();
  EXPECT_EQ(nnue.evaluate(pos), NnueNet::kPer1Scale);
  std::filesystem::remove(path);
}

TEST(EvalTest, ClampEvalStaysOutOfMateBand) {
  EXPECT_EQ(clamp_eval(0), 0);
  EXPECT_EQ(clamp_eval(kMaxEval + 50), kMaxEval);
  EXPECT_EQ(clamp_eval(-kMaxEval - 50), -kMaxEval);
  EXPECT_LT(kMaxEval, VALUE_MATE - 256);
}

TEST(EvalTest, SimpleEvalIsMaterialFromSideToMove) {
  init_bitboards();
  Zobrist::init();
  Position pos;
  pos.set_startpos();
  EXPECT_EQ(simple_eval(pos), 0);
  pos.set_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");
  EXPECT_EQ(simple_eval(pos), piece_value(QUEEN));
  pos.set_fen("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1");
  EXPECT_EQ(simple_eval(pos), -piece_value(QUEEN));
}

TEST(NnueTest, Frozen768AddsFullClassicalExtras) {
  init_bitboards();
  Zobrist::init();
  ASSERT_TRUE(Nnue::instance().load_default_from_hce());
  Position pos;
  pos.set_startpos();
  pos.set_use_extras(true);
  EXPECT_EQ(evaluate(pos), evaluate_nnue(pos) + classical_extras(pos));
  EXPECT_EQ(applied_extras(pos), classical_extras(pos));
}

TEST(NnueTest, Per1EvalMinmaxAndFadedExtras) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_eval.bin";
  {
    std::array<int32_t, NnueNet::kPer1Buckets> l3b{};
    l3b[7] = NnueNet::kPer1QA * NnueNet::kPer1QB;
    write_per1_net(path, std::vector<int16_t>(static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1Hidden, 0),
                   {}, l3b);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);

  pos.set_startpos();
  pos.set_use_extras(false);
  EXPECT_EQ(evaluate(pos), NnueNet::kPer1Scale);
  EXPECT_EQ(simple_eval(pos), 0);

  pos.set_use_extras(true);
  const int faded = 10 * (32 - 8) / 96;
  EXPECT_EQ(evaluate(pos), NnueNet::kPer1Scale + faded);
  EXPECT_EQ(applied_extras(pos), faded);
  EXPECT_LT(std::abs(faded), std::abs(classical_extras(pos)));
  EXPECT_NE(evaluate(pos), NnueNet::kPer1Scale + classical_extras(pos));

  pos.set_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");
  EXPECT_GE(std::abs(simple_eval(pos)), kPer1SimpleSkip);
  const int nnue_score = evaluate_nnue(pos);
  const int blended = (3 * nnue_score + simple_eval(pos)) / 4;
  pos.set_use_extras(true);
  EXPECT_EQ(evaluate(pos), clamp_eval(blended));
  EXPECT_EQ(applied_extras(pos), 0);
  pos.set_use_extras(false);
  EXPECT_EQ(evaluate(pos), clamp_eval(blended));
  EXPECT_EQ(applied_extras(pos), 0);
  std::filesystem::remove(path);
}

static void write_per1_simple_net(const std::filesystem::path& path, const std::vector<int16_t>& w0,
                                  const std::array<int16_t, NnueNet::kPer1SimpleHidden>& b0,
                                  const std::array<int16_t, 2 * NnueNet::kPer1SimpleHidden>& w1,
                                  int32_t b1) {
  std::ofstream out(path, std::ios::binary);
  out.write("NSCEPER1", 8);
  int32_t hdr[] = {NnueNet::kPer1SimpleHidden, NnueNet::kFeatures, 0, 0, 0,
                   NnueNet::kPer1QA,           NnueNet::kPer1QB,   NnueNet::kPer1Scale};
  out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(w0.data()), static_cast<std::streamsize>(w0.size() * 2));
  out.write(reinterpret_cast<const char*>(b0.data()), sizeof(b0));
  out.write(reinterpret_cast<const char*>(w1.data()), sizeof(w1));
  out.write(reinterpret_cast<const char*>(&b1), 4);
}

TEST(NnueTest, Per1SimpleBiasIsScaleCp) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_simple_bias.bin";
  {
    std::vector<int16_t> w0(
        static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1SimpleHidden, 0);
    write_per1_simple_net(path, w0, {}, {}, NnueNet::kPer1QA * NnueNet::kPer1QB);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  EXPECT_TRUE(nnue.uses_per1());
  EXPECT_TRUE(nnue.net().per1_simple);
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_startpos();
  EXPECT_EQ(nnue.evaluate(pos), NnueNet::kPer1Scale);
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1HlBiasIsScaleCp) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_hl_bias.bin";
  {
    std::ofstream out(path, std::ios::binary);
    out.write("NSCEPER1", 8);
    int32_t hdr[] = {NnueNet::kPer1SimpleHidden, NnueNet::kFeatures, 0, NnueNet::kPer1Hl, 1,
                     NnueNet::kPer1QA,           NnueNet::kPer1QB,   NnueNet::kPer1Scale};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    std::vector<int16_t> w0(
        static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1SimpleHidden, 0);
    out.write(reinterpret_cast<const char*>(w0.data()), static_cast<std::streamsize>(w0.size() * 2));
    std::array<int16_t, NnueNet::kPer1SimpleHidden> b0{};
    out.write(reinterpret_cast<const char*>(b0.data()), sizeof(b0));
    std::vector<int16_t> w1(static_cast<std::size_t>(NnueNet::kPer1Hl) * 2 * NnueNet::kPer1SimpleHidden,
                            0);
    out.write(reinterpret_cast<const char*>(w1.data()), static_cast<std::streamsize>(w1.size() * 2));
    std::array<int32_t, NnueNet::kPer1Hl> b1{};
    out.write(reinterpret_cast<const char*>(b1.data()), sizeof(b1));
    std::array<int16_t, NnueNet::kPer1Hl> w2{};
    out.write(reinterpret_cast<const char*>(w2.data()), sizeof(w2));
    int32_t b2 = NnueNet::kPer1QA * NnueNet::kPer1QB;
    out.write(reinterpret_cast<const char*>(&b2), 4);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  EXPECT_TRUE(nnue.net().per1_hl);
  EXPECT_FALSE(nnue.net().per1_simple);
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_startpos();
  EXPECT_EQ(nnue.evaluate(pos), NnueNet::kPer1Scale);
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1SimpleIncrementalMatchesRefresh) {
  init_bitboards();
  Zobrist::init();
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_simple_inc.bin";
  {
    std::vector<int16_t> w0(
        static_cast<std::size_t>(NnueNet::kFeatures) * NnueNet::kPer1SimpleHidden, 0);
    for (int h = 0; h < NnueNet::kPer1SimpleHidden; ++h) w0[h] = 1;
    std::array<int16_t, 2 * NnueNet::kPer1SimpleHidden> w1{};
    w1[0] = 1;
    write_per1_simple_net(path, w0, {}, w1, 0);
  }
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_startpos();
  NnueAccumulator refreshed;
  nnue.refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1);
  MoveList list;
  generate_legal(pos, list);
  ASSERT_GT(list.size, 0);
  StateInfo st;
  pos.do_move(list.moves[0], st);
  nnue.refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1);
  EXPECT_EQ(nnue.evaluate(pos), nnue.evaluate(refreshed, pos.side_to_move()));
  std::filesystem::remove(path);
}


// Any-width simple / HL nets written from flat vectors. `buckets` 0 is the
// single-output simple net; `hl` writes the 32-unit hidden layer instead.
struct Per1Flat {
  int hidden = 0;
  int buckets = 0;
  bool hl = false;
  std::vector<int16_t> w0, b0, w1;
  std::vector<int32_t> b1;
  std::vector<int16_t> w2;
  int32_t b2 = 0;
};

static void write_per1_flat(const std::filesystem::path& path, const Per1Flat& net) {
  std::ofstream out(path, std::ios::binary);
  out.write("NSCEPER1", 8);
  int32_t hdr[] = {net.hidden,       NnueNet::kFeatures, net.buckets,          net.hl ? NnueNet::kPer1Hl : 0,
                   net.hl ? 1 : 0,   NnueNet::kPer1QA,   NnueNet::kPer1QB,     NnueNet::kPer1Scale};
  out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(net.w0.data()), static_cast<std::streamsize>(net.w0.size() * 2));
  out.write(reinterpret_cast<const char*>(net.b0.data()), static_cast<std::streamsize>(net.b0.size() * 2));
  out.write(reinterpret_cast<const char*>(net.w1.data()), static_cast<std::streamsize>(net.w1.size() * 2));
  out.write(reinterpret_cast<const char*>(net.b1.data()), static_cast<std::streamsize>(net.b1.size() * 4));
  if (net.hl) {
    out.write(reinterpret_cast<const char*>(net.w2.data()), static_cast<std::streamsize>(net.w2.size() * 2));
    out.write(reinterpret_cast<const char*>(&net.b2), 4);
  }
}

// Deterministic weights. `w1_limit` bounds the SCReLU-layer weights: 127 keeps
// the 16-bit kernel, anything larger must fall back to the wide path.
static Per1Flat random_per1_flat(int hidden, int buckets, bool hl, int w1_limit, uint32_t seed) {
  uint32_t state = seed;
  auto next = [&](int limit) {
    state = state * 1664525u + 1013904223u;
    return static_cast<int>((state >> 8) % static_cast<uint32_t>(2 * limit + 1)) - limit;
  };
  Per1Flat net;
  net.hidden = hidden;
  net.buckets = buckets;
  net.hl = hl;
  net.w0.resize(static_cast<std::size_t>(NnueNet::kFeatures) * hidden);
  // Up to 32 active features of ±40 around a bias of 100 reaches both clamps.
  for (auto& w : net.w0) w = static_cast<int16_t>(next(40));
  net.b0.resize(hidden);
  for (auto& b : net.b0) b = static_cast<int16_t>(100 + next(60));
  const int outputs = hl ? NnueNet::kPer1Hl : std::max(buckets, 1);
  net.w1.resize(static_cast<std::size_t>(outputs) * 2 * hidden);
  for (auto& w : net.w1) w = static_cast<int16_t>(next(w1_limit));
  net.b1.resize(outputs);
  for (auto& b : net.b1) b = next(4000);
  if (hl) {
    net.w2.resize(NnueNet::kPer1Hl);
    for (auto& w : net.w2) w = static_cast<int16_t>(next(127));
    net.b2 = next(4000);
  }
  return net;
}

// The published integer formula, one term at a time in 64 bits.
static int per1_flat_reference(const Per1Flat& net, const NnueAccumulator& acc, Color stm) {
  const int64_t qa = NnueNet::kPer1QA;
  const int64_t qb = NnueNet::kPer1QB;
  const int ft = net.hidden;
  auto sq = [&](Color c, int i) {
    const int64_t x = std::clamp<int64_t>(acc.per1[c][i], 0, qa);
    return x * x;
  };
  auto dot = [&](const int16_t* w) {
    int64_t s = 0;
    for (int i = 0; i < ft; ++i) s += sq(stm, i) * w[i] + sq(~stm, i) * w[ft + i];
    return s;
  };
  int64_t sum = 0;
  if (net.hl) {
    for (int j = 0; j < NnueNet::kPer1Hl; ++j) {
      const int64_t pre = dot(net.w1.data() + static_cast<std::size_t>(j) * 2 * ft) / qa + net.b1[j];
      const int64_t x = std::clamp<int64_t>(pre / qb, 0, qa);
      sum += x * x * net.w2[j];
    }
    sum = sum / qa + net.b2;
  } else {
    const int bucket = net.buckets ? per1_output_bucket(acc.piece_count) : 0;
    sum = dot(net.w1.data() + static_cast<std::size_t>(bucket) * 2 * ft) / qa + net.b1[bucket];
  }
  return static_cast<int>(sum * NnueNet::kPer1Scale / (qa * qb));
}

static const char* const kPer1Fens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R b KQ - 4 8",
    "8/5pk1/6p1/3R4/1r6/6P1/5PK1/8 w - - 0 40",
    "8/8/4k3/8/8/3K4/4P3/8 b - - 0 60",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 80",
};

TEST(NnueTest, Per1SquareKernelMatchesTheWideFormula) {
  init_bitboards();
  Zobrist::init();
  struct Case {
    int hidden, buckets;
    bool hl;
    int w1_limit;
    bool fast;
  };
  // 127 is the edge of the 16-bit kernel; 128 must take the wide path. 1024
  // is the widest accumulator, where a 32-bit lane is closest to overflow.
  const Case cases[] = {
      {512, 0, false, 127, true},  {512, 8, false, 127, true},  {1024, 8, false, 127, true},
      {768, 8, false, 127, true},  {512, 8, false, 128, false}, {512, 0, true, 127, true},
      {1024, 0, true, 127, true},  {512, 0, true, 300, false},
  };
  uint32_t seed = 20261112;
  for (const Case& c : cases) {
    const Per1Flat flat = random_per1_flat(c.hidden, c.buckets, c.hl, c.w1_limit, seed++);
    auto path = std::filesystem::temp_directory_path() / "nsce_per1_flat.bin";
    write_per1_flat(path, flat);
    Nnue nnue;
    ASSERT_TRUE(nnue.load(path.string())) << c.hidden << "/" << c.buckets << "/" << c.hl;
    EXPECT_EQ(nnue.net().per1_fast, c.fast);
    EXPECT_EQ(nnue.net().per1_ft, c.hidden);
    EXPECT_EQ(nnue.net().per1_hl, c.hl);
    EXPECT_EQ(nnue.net().per1_out_buckets, c.buckets ? c.buckets : 1);
    for (const char* fen : kPer1Fens) {
      Position pos;
      pos.set_nnue(&nnue);
      pos.set_use_extras(false);
      pos.set_fen(fen);
      EXPECT_EQ(nnue.evaluate(pos), per1_flat_reference(flat, pos.nnue_acc(), pos.side_to_move()))
          << fen << " hidden=" << c.hidden << " buckets=" << c.buckets << " hl=" << c.hl
          << " limit=" << c.w1_limit;
    }
    std::filesystem::remove(path);
  }
}

TEST(NnueTest, Per1SquareKernelSurvivesSaturatedInputs) {
  init_bitboards();
  Zobrist::init();
  // Every activation at qa and every weight at +127: the largest sum the
  // 32-bit lanes ever hold. Exact here means no lane wrapped.
  for (const bool hl : {false, true}) {
    Per1Flat flat;
    flat.hidden = NnueNet::kPer1MaxFt;
    flat.buckets = hl ? 0 : NnueNet::kPer1Buckets;
    flat.hl = hl;
    flat.w0.assign(static_cast<std::size_t>(NnueNet::kFeatures) * flat.hidden, 0);
    flat.b0.assign(flat.hidden, 1000);
    const int outputs = hl ? NnueNet::kPer1Hl : NnueNet::kPer1Buckets;
    flat.w1.assign(static_cast<std::size_t>(outputs) * 2 * flat.hidden, 127);
    flat.b1.assign(outputs, 0);
    flat.w2.assign(NnueNet::kPer1Hl, 1);
    auto path = std::filesystem::temp_directory_path() / "nsce_per1_saturated.bin";
    write_per1_flat(path, flat);
    Nnue nnue;
    ASSERT_TRUE(nnue.load(path.string()));
    ASSERT_TRUE(nnue.net().per1_fast);
    Position pos;
    pos.set_nnue(&nnue);
    pos.set_use_extras(false);
    pos.set_startpos();
    EXPECT_EQ(nnue.evaluate(pos), per1_flat_reference(flat, pos.nnue_acc(), pos.side_to_move()));
    std::filesystem::remove(path);
  }
}

TEST(NnueTest, Per1SimpleOutputBucketFollowsPieceCount) {
  init_bitboards();
  Zobrist::init();
  Per1Flat flat;
  flat.hidden = 256;
  flat.buckets = NnueNet::kPer1Buckets;
  flat.w0.assign(static_cast<std::size_t>(NnueNet::kFeatures) * flat.hidden, 0);
  flat.b0.assign(flat.hidden, 0);
  flat.w1.assign(static_cast<std::size_t>(flat.buckets) * 2 * flat.hidden, 0);
  // Bucket b answers (b + 1) pawns, so the score names the bucket that was read.
  for (int b = 0; b < flat.buckets; ++b)
    flat.b1.push_back((b + 1) * NnueNet::kPer1QA * NnueNet::kPer1QB / 4);
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_buckets.bin";
  write_per1_flat(path, flat);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  EXPECT_TRUE(nnue.net().per1_simple);
  EXPECT_EQ(nnue.net().per1_out_buckets, NnueNet::kPer1Buckets);
  const std::pair<const char*, int> expected[] = {
      {kPer1Fens[0], 7},  // 32 pieces
      {kPer1Fens[2], 1},  // 8 pieces
      {kPer1Fens[3], 0},  // 3 pieces
      {kPer1Fens[4], 0},  // bare kings
  };
  for (const auto& [fen, bucket] : expected) {
    Position pos;
    pos.set_nnue(&nnue);
    pos.set_use_extras(false);
    pos.set_fen(fen);
    EXPECT_EQ(nnue.evaluate(pos), (bucket + 1) * NnueNet::kPer1Scale / 4) << fen;
  }
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1WideAccumulatorStaysIncremental) {
  init_bitboards();
  Zobrist::init();
  const Per1Flat flat = random_per1_flat(NnueNet::kPer1MaxFt, NnueNet::kPer1Buckets, false, 127, 7);
  auto path = std::filesystem::temp_directory_path() / "nsce_per1_wide_inc.bin";
  write_per1_flat(path, flat);
  Nnue nnue;
  ASSERT_TRUE(nnue.load(path.string()));
  Position pos;
  pos.set_nnue(&nnue);
  pos.set_use_extras(false);
  pos.set_fen(kPer1Fens[1]);
  std::array<StateInfo, 6> states;
  std::array<Move, 6> played{};
  // Walk six plies, capture-first so the piece count (and the bucket) moves.
  for (int ply = 0; ply < 6; ++ply) {
    MoveList list;
    generate_legal(pos, list);
    ASSERT_GT(list.size, 0);
    Move pick = list.moves[0];
    for (int i = 0; i < list.size; ++i)
      if (list.moves[i].is_capture()) pick = list.moves[i];
    played[ply] = pick;
    pos.do_move(pick, states[ply]);
    NnueAccumulator refreshed;
    nnue.refresh(pos, refreshed);
    EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1) << "ply " << ply;
    EXPECT_EQ(pos.nnue_acc().piece_count, refreshed.piece_count) << "ply " << ply;
    EXPECT_EQ(nnue.evaluate(pos), per1_flat_reference(flat, refreshed, pos.side_to_move()));
  }
  for (int ply = 5; ply >= 0; --ply) pos.undo_move(played[ply], states[ply]);
  NnueAccumulator refreshed;
  nnue.refresh(pos, refreshed);
  EXPECT_EQ(pos.nnue_acc().per1, refreshed.per1);
  std::filesystem::remove(path);
}

TEST(NnueTest, Per1RejectsWidthsTheKernelsCannotStep) {
  init_bitboards();
  Zobrist::init();
  for (const int hidden : {24, NnueNet::kPer1MaxFt + 16}) {
    Per1Flat flat;
    flat.hidden = hidden;
    flat.w0.assign(static_cast<std::size_t>(NnueNet::kFeatures) * hidden, 0);
    flat.b0.assign(hidden, 0);
    flat.w1.assign(2 * static_cast<std::size_t>(hidden), 0);
    flat.b1.assign(1, 0);
    auto path = std::filesystem::temp_directory_path() / "nsce_per1_badwidth.bin";
    write_per1_flat(path, flat);
    Nnue nnue;
    EXPECT_FALSE(nnue.load(path.string())) << hidden;
    std::filesystem::remove(path);
  }
}

#include "nsce/nnue.hpp"
#include "nsce/board.hpp"
#include "nsce/bitboard.hpp"
#include "nsce/movegen.hpp"
#include "nsce/zobrist.hpp"
#include "nsce/eval.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

// nsce_bench_nnue [iters] [EvalFile] [walk games]
//
// Line 1: latency of evaluate() on the start position (accumulator ready).
// Line 2 (walk games > 0): a fixed set of random games replayed with
// do_move/undo_move, timed twice: once with an evaluate() at every node and
// once without. update_ns is one do_move + undo_move (king-bucket refreshes
// included), eval_ns is one evaluate() of a real game position. For layered
// PER2 nets, nnz_pct is the share of non-zero pairwise inputs to the first
// layer, which sets the cost of the sparse kernel.

static bool load_eval_net(const char* path, std::string& identity) {
  using namespace nsce;
  identity = (path && path[0]) ? path : "internal";
  if (identity == "internal" || identity == "hce") return Nnue::instance().load_default_from_hce();
  return Nnue::instance().load(identity);
}

namespace {

using namespace nsce;

struct Game {
  std::string fen;
  std::vector<Move> moves;
};

std::vector<Game> record_games(int games, int plies) {
  static const char* kFens[] = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "r4rk1/1pp1qppp/p1np1n2/8/2B1P3/2N2Q1p/PPP2PPP/R1B2RK1 w - - 0 10",
      "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "2r3k1/pp3ppp/4p3/8/3P4/P4N2/1P3PPP/2R3K1 w - - 0 1",
  };
  std::mt19937 rng(12345);
  std::vector<Game> out;
  for (int g = 0; g < games; ++g) {
    Game game{kFens[g % 6], {}};
    Position pos;
    pos.set_fen(game.fen);
    std::vector<StateInfo> states(plies);
    for (int ply = 0; ply < plies; ++ply) {
      MoveList list;
      generate_legal(pos, list);
      if (list.size == 0) break;
      // Search spends most nodes on captures (quiescence); weight them up.
      std::vector<Move> caps;
      for (int i = 0; i < list.size; ++i)
        if (list.moves[i].is_capture()) caps.push_back(list.moves[i]);
      const Move m = (!caps.empty() && rng() % 3 == 0) ? caps[rng() % caps.size()] : list.moves[rng() % list.size];
      pos.do_move(m, states[ply]);
      game.moves.push_back(m);
    }
    out.push_back(std::move(game));
  }
  return out;
}

// One pass over every game: walk forward, then unwind. Returns nodes visited.
long replay(const std::vector<Game>& games, bool eval, volatile int& sink) {
  long nodes = 0;
  Position pos;
  std::vector<StateInfo> states(512);
  for (const Game& g : games) {
    pos.set_fen(g.fen);
    for (std::size_t i = 0; i < g.moves.size(); ++i) {
      pos.do_move(g.moves[i], states[i]);
      if (eval) sink += Nnue::instance().evaluate(pos);
      ++nodes;
    }
    for (std::size_t i = g.moves.size(); i-- > 0;) pos.undo_move(g.moves[i], states[i]);
  }
  return nodes;
}

// Percent of non-zero inputs, and of non-zero 4-input chunks (what the kernel visits).
std::pair<double, double> nnz_percent(const std::vector<Game>& games) {
  const NnueNet& net = Nnue::instance().net();
  if (!net.per2 || !net.per2_layered) return {-1.0, -1.0};
  const int half = net.per1_ft / 2;
  long nonzero = 0, total = 0, chunks = 0, chunk_total = 0;
  Position pos;
  std::vector<StateInfo> states(512);
  for (const Game& g : games) {
    pos.set_fen(g.fen);
    for (std::size_t i = 0; i < g.moves.size(); ++i) {
      pos.do_move(g.moves[i], states[i]);
      for (int side = 0; side < 2; ++side) {
        const auto& a = pos.nnue_acc().per1[side];
        bool any = false;
        for (int j = 0; j < half; ++j) {
          const int x = std::clamp(static_cast<int>(a[j]), 0, net.per1_qa);
          const int y = std::clamp(static_cast<int>(a[half + j]), 0, net.per1_qa);
          const bool nz = ((x * y + 256) >> 9) != 0;
          nonzero += nz;
          any = any || nz;
          ++total;
          if (j % 4 == 3) {
            chunks += any;
            ++chunk_total;
            any = false;
          }
        }
      }
    }
  }
  if (!total) return {0.0, 0.0};
  return {100.0 * static_cast<double>(nonzero) / static_cast<double>(total),
          100.0 * static_cast<double>(chunks) / static_cast<double>(chunk_total)};
}

double seconds_of(const std::vector<Game>& games, bool eval, int reps, volatile int& sink, long& nodes) {
  // Best of reps: the host may be shared.
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    nodes = replay(games, eval, sink);
    const auto t1 = std::chrono::steady_clock::now();
    best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  init_bitboards();
  Zobrist::init();
  std::string eval_identity;
  if (!load_eval_net(argc > 2 ? argv[2] : nullptr, eval_identity)) {
    std::fprintf(stderr, "nsce_bench_nnue: unable to load EvalFile %s\n", eval_identity.c_str());
    return 2;
  }

  int iters = 100000;
  if (argc > 1) iters = std::atoi(argv[1]);
  const int walk_games = argc > 3 ? std::atoi(argv[3]) : 0;

  Position pos;
  pos.set_startpos();

  // Warmup
  for (int i = 0; i < 1000; ++i) (void)evaluate(pos);

  auto t0 = std::chrono::steady_clock::now();
  volatile int sink = 0;
  for (int i = 0; i < iters; ++i) sink += evaluate(pos);
  auto t1 = std::chrono::steady_clock::now();
  double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
  std::printf("nnue_eval_latency_ns=%.1f iters=%d sink=%d eval_file=%s\n", ns, iters, sink,
              eval_identity.c_str());

  if (walk_games > 0) {
    const std::vector<Game> games = record_games(walk_games, 120);
    long nodes = 0;
    (void)replay(games, true, sink);  // warm caches
    const double with_eval = seconds_of(games, true, 5, sink, nodes);
    const double updates = seconds_of(games, false, 5, sink, nodes);
    const double update_ns = 1e9 * updates / static_cast<double>(nodes);
    const double eval_ns = 1e9 * std::max(0.0, with_eval - updates) / static_cast<double>(nodes);
    const auto [nnz, nnz_chunks] = nnz_percent(games);
    std::printf("nnue_walk nodes=%ld update_ns=%.1f eval_ns=%.1f node_ns=%.1f nnz_pct=%.1f nnz_chunk_pct=%.1f eval_file=%s\n",
                nodes, update_ns, eval_ns, 1e9 * with_eval / static_cast<double>(nodes), nnz, nnz_chunks,
                eval_identity.c_str());
  }
  return 0;
}

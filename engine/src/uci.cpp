#include "nsce/uci.hpp"

#include "nsce/bitboard.hpp"
#include "nsce/controller.hpp"
#include "nsce/eval.hpp"
#include "nsce/movegen.hpp"
#include "nsce/nnue.hpp"
#include "nsce/perft.hpp"
#include "nsce/policy.hpp"
#include "nsce/tune.hpp"
#include "nsce/zobrist.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>

#ifndef NSCE_VERSION
#define NSCE_VERSION "dev"
#endif

namespace nsce {

bool UciCursor::next(std::string& out) {
  while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
  if (pos >= line.size()) return false;
  const std::size_t start = pos;
  while (pos < line.size() && !std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
  out.assign(line.data() + start, pos - start);
  return true;
}

bool UciCursor::next_int(int& out) {
  std::string tok;
  if (!next(tok)) return false;
  char* end = nullptr;
  const long v = std::strtol(tok.c_str(), &end, 10);
  if (!end || end == tok.c_str()) return false;
  out = static_cast<int>(v);
  return true;
}

bool UciCursor::next_i64(int64_t& out) {
  std::string tok;
  if (!next(tok)) return false;
  char* end = nullptr;
  const long long v = std::strtoll(tok.c_str(), &end, 10);
  if (!end || end == tok.c_str()) return false;
  out = static_cast<int64_t>(v);
  return true;
}

namespace {
bool read_stdin_line(std::string& out) {
  out.clear();
  char buf[512];
  bool any = false;
  while (std::fgets(buf, sizeof(buf), stdin)) {
    any = true;
    const std::size_t n = std::char_traits<char>::length(buf);
    if (n > 0 && buf[n - 1] == '\n') {
      out.append(buf, n - 1);
      return true;
    }
    out.append(buf, n);
  }
  return any;
}
}  // namespace

Uci::Uci() {
  init_bitboards();
  Zobrist::init();
  if (!context_.nnue.load("nets/nnue_trained.bin")) context_.nnue.load_default_from_hce();
  context_.nnue.set_enabled(context_.nnue_wanted);
  context_.policy.load_default();
  context_.policy.set_enabled(false);
  context_.controller.load_default();
  context_.controller.set_enabled(false);
  pos_.set_startpos();
  pos_.set_nnue(&context_.nnue);
  pos_.set_use_extras(context_.use_extras);
  search_.set_policy(&context_.policy);
  search_.set_controller(&context_.controller);
  search_.set_hash_mb(16);
  search_.set_position(pos_);
}

Uci::~Uci() { stop_search(); }

void Uci::stop_search() {
  search_.stop();
  if (search_thread_.joinable()) search_thread_.join();
}

void Uci::loop() {
  std::string line;
  while (read_stdin_line(line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    handle_command(line);
    if (line == "quit") break;
  }
  stop_search();
}

void Uci::handle_command(const std::string& line) {
  UciCursor is{line, 0};
  std::string token;
  is.next(token);

  if (token == "uci") {
    std::printf(
        "id name NSCE %s\n"
        "id author Gonzalo\n"
        "option name Hash type spin default 16 min 1 max 4096\n"
        "option name Clear Hash type button\n"
        "option name Threads type spin default 1 min 1 max 64\n"
        "option name MoveOverhead type spin default 10 min 0 max 5000\n"
        "option name UseNNUE type check default true\n"
        "option name UsePolicy type check default false\n"
        "option name UseSearchController type check default false\n"
        "option name UseTT type check default true\n"
        "option name UseSEE type check default true\n"
        "option name UseLMR type check default true\n"
        "option name UseNullMove type check default true\n"
        "option name UseFutility type check default true\n"
        "option name UseLMP type check default true\n"
        "option name UseRazoring type check default true\n"
        "option name UseRFP type check default true\n"
        "option name UseProbCut type check default true\n"
        "option name UseExtras type check default true\n"
        "option name EvalScale type spin default 1000 min 250 max 4000\n",
        NSCE_VERSION);
#if defined(NSCE_TUNE)
    for (const std::string& tune_line : tune_uci_lines(search_.tune())) std::printf("%s\n", tune_line.c_str());
#endif
    std::fputs(
        "option name EvalFile type string default nets/nnue_trained.bin\n"
        "option name PolicyFile type string default <internal>\n"
        "option name ControllerFile type string default <internal>\n"
        "option name TelemetryFile type string default <empty>\n"
        "option name LeafTelemetryFile type string default <empty>\n"
        "uciok\n",
        stdout);
    std::fflush(stdout);
  } else if (token == "isready") {
    std::puts("readyok");
    std::fflush(stdout);
  } else if (token == "ucinewgame") {
    stop_search();
    pos_.set_startpos();
    search_.clear_search_state();
    search_.set_position(pos_);
  } else if (token == "position") {
    stop_search();
    const std::string previous_fen = pos_.fen();
    try {
      handle_position(is);
    } catch (const std::exception& error) {
      pos_.set_fen(previous_fen);
      search_.set_position(pos_);
      std::printf("info string invalid position: %s\n", error.what());
      std::fflush(stdout);
    }
  } else if (token == "go") {
    handle_go(is);
  } else if (token == "stop") {
    stop_search();
  } else if (token == "ponderhit") {
    search_.ponder_hit();
  } else if (token == "setoption") {
    stop_search();
    handle_setoption(is);
  } else if (token == "bench") {
    stop_search();
    int depth = 5;
    is.next_int(depth);
    bench(depth);
  } else if (token == "perft") {
    stop_search();
    int depth = 4;
    is.next_int(depth);
    auto t0 = std::chrono::steady_clock::now();
    uint64_t nodes = perft(pos_, depth);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::printf("perft(%d) = %" PRIu64 " time %lld ms\n", depth, nodes, static_cast<long long>(ms));
    std::fflush(stdout);
  } else if (token == "d") {
    const std::string f = pos_.fen();
    std::puts(f.c_str());
    std::fflush(stdout);
  } else if (token == "status") {
    MoveList list;
    generate_legal(pos_, list);
    if (list.size == 0) {
      std::puts(pos_.in_check() ? "checkmate" : "stalemate");
    } else if (pos_.is_draw()) {
      std::puts("draw");
    } else {
      std::puts("ongoing");
    }
    std::fflush(stdout);
  } else if (token == "legalmoves") {
    MoveList list;
    generate_legal(pos_, list);
    std::fputs("legalmoves", stdout);
    for (Move move : list) std::printf(" %s", move_to_uci(move).c_str());
    std::putchar('\n');
    std::fflush(stdout);
  } else if (token == "eval") {
    std::string mode;
    is.next(mode);
    if (mode == "details") {
      std::printf("eval %d nnue %d extras %d simple %d use_extras %d\n", evaluate(pos_), evaluate_nnue(pos_),
                  applied_extras(pos_), simple_eval(pos_), pos_.use_extras() ? 1 : 0);
    } else {
      std::printf("eval %d\n", evaluate(pos_));
    }
    std::fflush(stdout);
  } else if (token == "hashfull") {
    std::printf("hashfull %d\n", search_.hashfull());
    std::fflush(stdout);
  } else if (token == "quit") {
    stop_search();
  }
}

void Uci::handle_position(UciCursor& is) {
  std::string token;
  is.next(token);
  if (token == "startpos") {
    pos_.set_startpos();
    token.clear();
    is.next(token);  // optional "moves"
  } else if (token == "fen") {
    std::string fen, part;
    // fen has 6 fields
    for (int i = 0; i < 6 && is.next(part); ++i) {
      if (i) fen += ' ';
      fen += part;
    }
    pos_.set_fen(fen);
    token.clear();
    is.next(token);  // optional "moves"
  }

  if (token == "moves") {
    while (is.next(token)) {
      Move m = parse_uci_move(pos_, token);
      if (!m) break;
      StateInfo st;
      pos_.do_move(m, st);
    }
  }
  search_.set_position(pos_);
}

void Uci::handle_go(UciCursor& is) {
  stop_search();
  SearchLimits limits;
  std::string token;
  while (is.next(token)) {
    if (token == "depth")
      is.next_int(limits.depth);
    else if (token == "nodes")
      is.next_i64(limits.nodes);
    else if (token == "movetime")
      is.next_int(limits.movetime_ms);
    else if (token == "wtime")
      is.next_int(limits.wtime);
    else if (token == "btime")
      is.next_int(limits.btime);
    else if (token == "winc")
      is.next_int(limits.winc);
    else if (token == "binc")
      is.next_int(limits.binc);
    else if (token == "movestogo")
      is.next_int(limits.movestogo);
    else if (token == "infinite")
      limits.infinite = true;
    else if (token == "ponder")
      limits.ponder = true;
    else if (token == "searchmoves") {
      while (is.next(token)) {
        Move move = parse_uci_move(pos_, token);
        if (move) limits.searchmoves.push_back(move);
      }
      break;
    }
  }
  if (limits.depth == 0 && limits.movetime_ms == 0 && limits.wtime == 0 && limits.btime == 0 && limits.nodes == 0 &&
      !limits.infinite && !limits.ponder)
    limits.depth = 6;

  search_.set_position(pos_);
  search_.prepare();
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
  {
    SearchInfo info = search_.go_prepared(limits);
    std::printf("bestmove %s\n", info.best_move ? move_to_uci(info.best_move).c_str() : "0000");
    std::fflush(stdout);
  }
#else
  search_thread_ = std::thread([this, limits]() {
    SearchInfo info = search_.go_prepared(limits);
    static std::mutex io_mu;
    std::lock_guard<std::mutex> lock(io_mu);
    std::printf("bestmove %s\n", info.best_move ? move_to_uci(info.best_move).c_str() : "0000");
    std::fflush(stdout);
  });
#endif
}

void Uci::handle_setoption(UciCursor& is) {
  std::string token, name, value;
  is.next(token);  // name
  is.next(name);
  while (is.next(token) && token != "value") {
    name += ' ';
    name += token;
  }
  is.next(value);
  try {
    if (name == "Hash") {
      const auto hash = std::clamp<std::size_t>(std::stoul(value), 1, 4096);
      search_.set_hash_mb(hash);
    } else if (name == "Threads") {
      search_.set_threads(std::clamp(std::stoi(value), 1, 64));
    } else if (name == "MoveOverhead") {
      search_.set_move_overhead(std::stoi(value));
    }
  else if (name == "UseNNUE") {
    context_.nnue_wanted = (value == "true" || value == "1");
    context_.nnue.set_enabled(context_.nnue_wanted);
    pos_.set_nnue(&context_.nnue);
    pos_.set_fen(pos_.fen());
    search_.clear_search_state();
    search_.set_position(pos_);
  } else if (name == "UsePolicy") {
    context_.policy.set_enabled(value == "true" || value == "1");
  } else if (name == "UseSearchController") {
    context_.controller.set_enabled(value == "true" || value == "1");
  } else if (name == "UseTT") {
    search_.set_use_tt(value == "true" || value == "1");
  } else if (name == "UseSEE") {
    search_.set_use_see(value == "true" || value == "1");
  } else if (name == "UseLMR") {
    search_.set_use_lmr(value == "true" || value == "1");
  } else if (name == "UseNullMove") {
    search_.set_use_null_move(value == "true" || value == "1");
  } else if (name == "UseFutility") {
    search_.set_use_futility(value == "true" || value == "1");
  } else if (name == "UseLMP") {
    search_.set_use_lmp(value == "true" || value == "1");
  } else if (name == "UseRazoring") {
    search_.set_use_razoring(value == "true" || value == "1");
  } else if (name == "UseRFP") {
    search_.set_use_rfp(value == "true" || value == "1");
  } else if (name == "UseProbCut") {
    search_.set_use_probcut(value == "true" || value == "1");
  } else if (name == "UseExtras") {
    context_.use_extras = value == "true" || value == "1";
    pos_.set_use_extras(context_.use_extras);
    search_.clear_search_state();
    search_.set_position(pos_);
  } else if (name == "EvalScale") {
    search_.set_eval_scale(std::stoi(value));
    search_.clear_search_state();
  } else if (name == "EvalFile") {
    if (value == "<internal>" || value == "internal" || value == "hce") {
      context_.nnue.load_default_from_hce();
    } else {
      if (!context_.nnue.load(value)) {
        std::printf("info string error loading EvalFile %s\n", value.c_str());
        std::fflush(stdout);
        return;
      }
    }
    context_.nnue.set_enabled(context_.nnue_wanted);
    pos_.set_nnue(&context_.nnue);
    pos_.set_fen(pos_.fen());
    search_.clear_search_state();
    search_.set_position(pos_);
  } else if (name == "PolicyFile") {
    if (value == "<internal>" || value == "internal")
      context_.policy.load_default();
    else if (!context_.policy.load(value)) {
      std::printf("info string error loading PolicyFile %s\n", value.c_str());
      std::fflush(stdout);
    }
  } else if (name == "ControllerFile") {
    if (value == "<internal>" || value == "internal")
      context_.controller.load_default();
    else if (!context_.controller.load(value)) {
      std::printf("info string error loading ControllerFile %s\n", value.c_str());
      std::fflush(stdout);
    }
  } else if (name == "TelemetryFile") {
    context_.controller.set_telemetry(value);
  } else if (name == "LeafTelemetryFile") {
    search_.set_leaf_telemetry(value == "<empty>" ? "" : value);
  } else if (name == "Clear Hash") {
    search_.clear_hash();
#if defined(NSCE_TUNE)
  } else if (search_.set_tune_param(name, std::stoi(value))) {
    search_.clear_search_state();
#endif
  } else {
    std::printf("info string unknown option %s\n", name.c_str());
    std::fflush(stdout);
  }
  } catch (const std::exception& error) {
    std::printf("info string invalid option %s: %s\n", name.c_str(), error.what());
    std::fflush(stdout);
  }
}

void Uci::bench(int depth) {
  uint64_t nodes = search_.bench(depth);
  std::printf("Bench depth %d: %" PRIu64 " nodes\n", depth, nodes);
  std::fflush(stdout);
}

}  // namespace nsce

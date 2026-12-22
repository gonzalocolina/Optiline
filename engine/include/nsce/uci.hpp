#pragma once

#include "nsce/board.hpp"
#include "nsce/context.hpp"
#include "nsce/search.hpp"

#include <string>
#include <string_view>
#include <thread>

namespace nsce {

struct UciCursor {
  std::string_view line;
  std::size_t pos = 0;

  bool next(std::string& out);
  bool next_int(int& out);
  bool next_i64(int64_t& out);
};

class Uci {
 public:
  Uci();
  ~Uci();
  void loop();
  void bench(int depth = 6);

 private:
  void stop_search();
  void handle_command(const std::string& line);
  void handle_position(UciCursor& is);
  void handle_go(UciCursor& is);
  void handle_setoption(UciCursor& is);

  EngineContext context_;
  Position pos_;
  Search search_;
  std::thread search_thread_;
};

}  // namespace nsce

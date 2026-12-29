#include "nsce/movegen.hpp"

namespace nsce {
namespace {

void add_promo(MoveList& list, Square from, Square to, int flags) {
  for (PieceType pt : {QUEEN, ROOK, BISHOP, KNIGHT}) {
    list.add(Move::make(from, to, pt, flags | MF_PROMO));
  }
}

template <Color Us>
void generate_pawn_moves(const Position& pos, MoveList& list, bool captures_only,
                         Bitboard allowed = ~Bitboard{0}) {
  constexpr Color Them = Us == WHITE ? BLACK : WHITE;
  constexpr Bitboard Rank3 = Us == WHITE ? 0x0000000000FF0000ULL : 0x0000FF0000000000ULL;
  constexpr int Up = Us == WHITE ? 8 : -8;

  Bitboard pawns = pos.pieces(Us, PAWN);
  Bitboard empty = ~pos.occupied();
  Bitboard enemies = pos.pieces(Them);

  if (!captures_only) {
    Bitboard single = (Us == WHITE ? shift_north(pawns) : shift_south(pawns)) & empty & allowed;
    Bitboard doubles = (Us == WHITE ? shift_north(single & Rank3) : shift_south(single & Rank3)) & empty & allowed;

    Bitboard promo = single & (Us == WHITE ? Rank8BB : Rank1BB);
    Bitboard quiet = single & ~promo;

    while (quiet) {
      Square to = pop_lsb(quiet);
      Square from = static_cast<Square>(static_cast<int>(to) - Up);
      list.add(Move::make(from, to));
    }
    while (doubles) {
      Square to = pop_lsb(doubles);
      Square from = static_cast<Square>(static_cast<int>(to) - 2 * Up);
      list.add(Move::make(from, to, NO_PIECE_TYPE, MF_DOUBLE));
    }
    while (promo) {
      Square to = pop_lsb(promo);
      Square from = static_cast<Square>(static_cast<int>(to) - Up);
      add_promo(list, from, to, MF_NONE);
    }
  }

  Bitboard cap_left = (Us == WHITE ? shift_nw(pawns) : shift_sw(pawns)) & enemies & allowed;
  Bitboard cap_right = (Us == WHITE ? shift_ne(pawns) : shift_se(pawns)) & enemies & allowed;

  Bitboard promo_left = cap_left & (Us == WHITE ? Rank8BB : Rank1BB);
  Bitboard promo_right = cap_right & (Us == WHITE ? Rank8BB : Rank1BB);
  cap_left &= ~promo_left;
  cap_right &= ~promo_right;

  // White NW: +7, Black SW: -9; White NE: +9, Black SE: -7
  constexpr int LeftDelta = Us == WHITE ? 7 : -9;
  constexpr int RightDelta = Us == WHITE ? 9 : -7;

  while (cap_left) {
    Square to = pop_lsb(cap_left);
    Square from = static_cast<Square>(static_cast<int>(to) - LeftDelta);
    list.add(Move::make(from, to, NO_PIECE_TYPE, MF_CAPTURE));
  }
  while (cap_right) {
    Square to = pop_lsb(cap_right);
    Square from = static_cast<Square>(static_cast<int>(to) - RightDelta);
    list.add(Move::make(from, to, NO_PIECE_TYPE, MF_CAPTURE));
  }
  while (promo_left) {
    Square to = pop_lsb(promo_left);
    Square from = static_cast<Square>(static_cast<int>(to) - LeftDelta);
    add_promo(list, from, to, MF_CAPTURE);
  }
  while (promo_right) {
    Square to = pop_lsb(promo_right);
    Square from = static_cast<Square>(static_cast<int>(to) - RightDelta);
    add_promo(list, from, to, MF_CAPTURE);
  }

  Square ep = pos.ep_square();
  if (ep != SQ_NONE) {
    Bitboard ep_attackers = pawn_attacks_bb(Them, ep) & pawns;
    while (ep_attackers) {
      Square from = pop_lsb(ep_attackers);
      list.add(Move::make(from, ep, NO_PIECE_TYPE, MF_CAPTURE | MF_EP));
    }
  }
}

template <Color Us>
void generate_quiet_promotions(const Position& pos, MoveList& list) {
  constexpr int Up = Us == WHITE ? 8 : -8;
  Bitboard pawns = pos.pieces(Us, PAWN);
  Bitboard single = (Us == WHITE ? shift_north(pawns) : shift_south(pawns)) & ~pos.occupied();
  Bitboard promotions = single & (Us == WHITE ? Rank8BB : Rank1BB);
  while (promotions) {
    Square to = pop_lsb(promotions);
    Square from = static_cast<Square>(static_cast<int>(to) - Up);
    add_promo(list, from, to, MF_NONE);
  }
}

template <Color Us>
void generate_piece_moves(const Position& pos, MoveList& list, bool captures_only,
                          Bitboard allowed = ~Bitboard{0}, bool include_king = true) {
  Bitboard us = pos.pieces(Us);
  Bitboard targets = captures_only ? pos.pieces(~Us) : ~us;
  targets &= allowed;

  Bitboard knights = pos.pieces(Us, KNIGHT);
  while (knights) {
    Square from = pop_lsb(knights);
    Bitboard att = knight_attacks_bb(from) & targets;
    while (att) {
      Square to = pop_lsb(att);
      int flags = (pos.piece_on(to) != NO_PIECE) ? MF_CAPTURE : MF_NONE;
      list.add(Move::make(from, to, NO_PIECE_TYPE, flags));
    }
  }

  auto emit_slider = [&](Bitboard pieces, auto attacks_fn) {
    while (pieces) {
      Square from = pop_lsb(pieces);
      Bitboard att = attacks_fn(from, pos.occupied()) & targets;
      while (att) {
        Square to = pop_lsb(att);
        int flags = (pos.piece_on(to) != NO_PIECE) ? MF_CAPTURE : MF_NONE;
        list.add(Move::make(from, to, NO_PIECE_TYPE, flags));
      }
    }
  };

  emit_slider(pos.pieces(Us, BISHOP), bishop_attacks_bb);
  emit_slider(pos.pieces(Us, ROOK), rook_attacks_bb);
  emit_slider(pos.pieces(Us, QUEEN), queen_attacks_bb);

  if (include_king) {
    Square ksq = pos.king_square(Us);
    Bitboard katt = king_attacks_bb(ksq) & targets;
    while (katt) {
      Square to = pop_lsb(katt);
      int flags = (pos.piece_on(to) != NO_PIECE) ? MF_CAPTURE : MF_NONE;
      list.add(Move::make(ksq, to, NO_PIECE_TYPE, flags));
    }
  }

  if (!captures_only && !pos.in_check()) {
    Bitboard occ = pos.occupied();
    if constexpr (Us == WHITE) {
      if ((pos.castling_rights() & WHITE_OO) && pos.piece_on(SQ_H1) == W_ROOK &&
          !(occ & (square_bb(SQ_F1) | square_bb(SQ_G1))) &&
          !pos.is_square_attacked(SQ_E1, BLACK, occ) && !pos.is_square_attacked(SQ_F1, BLACK, occ) &&
          !pos.is_square_attacked(SQ_G1, BLACK, occ)) {
        list.add(Move::make(SQ_E1, SQ_G1, NO_PIECE_TYPE, MF_CASTLE));
      }
      if ((pos.castling_rights() & WHITE_OOO) && pos.piece_on(SQ_A1) == W_ROOK &&
          !(occ & (square_bb(SQ_D1) | square_bb(SQ_C1) | square_bb(SQ_B1))) &&
          !pos.is_square_attacked(SQ_E1, BLACK, occ) && !pos.is_square_attacked(SQ_D1, BLACK, occ) &&
          !pos.is_square_attacked(SQ_C1, BLACK, occ)) {
        list.add(Move::make(SQ_E1, SQ_C1, NO_PIECE_TYPE, MF_CASTLE));
      }
    } else {
      if ((pos.castling_rights() & BLACK_OO) && pos.piece_on(SQ_H8) == B_ROOK &&
          !(occ & (square_bb(SQ_F8) | square_bb(SQ_G8))) &&
          !pos.is_square_attacked(SQ_E8, WHITE, occ) && !pos.is_square_attacked(SQ_F8, WHITE, occ) &&
          !pos.is_square_attacked(SQ_G8, WHITE, occ)) {
        list.add(Move::make(SQ_E8, SQ_G8, NO_PIECE_TYPE, MF_CASTLE));
      }
      if ((pos.castling_rights() & BLACK_OOO) && pos.piece_on(SQ_A8) == B_ROOK &&
          !(occ & (square_bb(SQ_D8) | square_bb(SQ_C8) | square_bb(SQ_B8))) &&
          !pos.is_square_attacked(SQ_E8, WHITE, occ) && !pos.is_square_attacked(SQ_D8, WHITE, occ) &&
          !pos.is_square_attacked(SQ_C8, WHITE, occ)) {
        list.add(Move::make(SQ_E8, SQ_C8, NO_PIECE_TYPE, MF_CASTLE));
      }
    }
  }
}

bool leaves_king_in_check(Position& pos, Move m) {
  StateInfo st;
  Color us = pos.side_to_move();
  pos.do_move(m, st);
  bool bad = pos.is_square_attacked(pos.king_square(us), ~us, pos.occupied());
  pos.undo_move(m, st);
  return bad;
}

bool legal_king_move(const Position& pos, Move move) {
  Color us = pos.side_to_move();
  Color them = ~us;
  Square from = move.from();
  Square to = move.to();
  Bitboard occupied = pos.occupied();

  if (!move.is_castle()) {
    Bitboard occupied_after = (occupied & ~square_bb(from)) | square_bb(to);
    return !pos.is_square_attacked(to, them, occupied_after);
  }

  bool kingside = file_of(to) > file_of(from);
  Square transit = static_cast<Square>(from + (kingside ? 1 : -1));
  Bitboard transit_occupied = (occupied & ~square_bb(from)) | square_bb(transit);
  if (pos.is_square_attacked(transit, them, transit_occupied)) return false;

  Square rook_from = kingside ? (us == WHITE ? SQ_H1 : SQ_H8) : (us == WHITE ? SQ_A1 : SQ_A8);
  Square rook_to = kingside ? (us == WHITE ? SQ_F1 : SQ_F8) : (us == WHITE ? SQ_D1 : SQ_D8);
  Bitboard final_occupied = occupied & ~square_bb(from) & ~square_bb(rook_from);
  final_occupied |= square_bb(to) | square_bb(rook_to);
  return !pos.is_square_attacked(to, them, final_occupied);
}

template <Color Us>
void generate_king_moves(const Position& pos, MoveList& list) {
  const Square king = pos.king_square(Us);
  Bitboard targets = king_attacks_bb(king) & ~pos.pieces(Us);
  while (targets) {
    Square to = pop_lsb(targets);
    const int flags = pos.piece_on(to) != NO_PIECE ? MF_CAPTURE : MF_NONE;
    list.add(Move::make(king, to, NO_PIECE_TYPE, flags));
  }
}

}  // namespace

void generate_pseudo_legal(const Position& pos, MoveList& list) {
  list.size = 0;
  if (pos.side_to_move() == WHITE) {
    generate_pawn_moves<WHITE>(pos, list, false);
    generate_piece_moves<WHITE>(pos, list, false);
  } else {
    generate_pawn_moves<BLACK>(pos, list, false);
    generate_piece_moves<BLACK>(pos, list, false);
  }
}

void generate_captures(const Position& pos, MoveList& list) {
  list.size = 0;
  if (pos.side_to_move() == WHITE) {
    generate_pawn_moves<WHITE>(pos, list, true);
    generate_piece_moves<WHITE>(pos, list, true);
  } else {
    generate_pawn_moves<BLACK>(pos, list, true);
    generate_piece_moves<BLACK>(pos, list, true);
  }
}

void generate_noisy(const Position& pos, MoveList& list) {
  generate_captures(pos, list);
  if (pos.side_to_move() == WHITE)
    generate_quiet_promotions<WHITE>(pos, list);
  else
    generate_quiet_promotions<BLACK>(pos, list);
}

void filter_legal(const Position& pos, const MoveList& pseudo, MoveList& list) {
  list.size = 0;

  const Color us = pos.side_to_move();
  const Square king = pos.king_square(us);
  const Bitboard checkers = pos.checkers();
  const int check_count = popcount(checkers);
  const Bitboard pinned = pos.blockers_for_king();

  // Most search nodes are not in check, have no pinned piece, and do not
  // expose an en-passant discovered check. In that common case every
  // non-king pseudo move is legal; avoid the full filtering branch tree.
  if (check_count == 0 && pinned == 0 && pos.ep_square() == SQ_NONE) {
    for (int i = 0; i < pseudo.size; ++i) {
      Move move = pseudo.moves[i];
      if (type_of(pos.piece_on(move.from())) == KING && !legal_king_move(pos, move)) continue;
      list.add(move);
    }
    return;
  }

  Bitboard evasion_mask = ~Bitboard{0};
  Square checker = SQ_NONE;
  if (check_count == 1) {
    checker = lsb(checkers);
    evasion_mask = square_bb(checker) | between_bb(king, checker);
  }

  for (int i = 0; i < pseudo.size; ++i) {
    Move move = pseudo.moves[i];
    Piece moving = pos.piece_on(move.from());
    if (moving == NO_PIECE) continue;

    if (type_of(moving) == KING) {
      if (legal_king_move(pos, move)) list.add(move);
      continue;
    }

    if (check_count >= 2) continue;
    if ((pinned & square_bb(move.from())) && !(line_bb(king, move.from()) & square_bb(move.to()))) continue;

    if (check_count == 1) {
      bool evades = evasion_mask & square_bb(move.to());
      if (move.is_ep()) {
        Square captured = static_cast<Square>(move.to() + (us == WHITE ? -8 : 8));
        evades = evades || captured == checker;
      }
      if (!evades) continue;
    }

    if (move.is_ep()) {
      Position& mutable_pos = const_cast<Position&>(pos);
      if (leaves_king_in_check(mutable_pos, move)) continue;
    }
    list.add(move);
  }
}

void generate_legal(const Position& pos, MoveList& list) {
  MoveList pseudo;
  generate_pseudo_legal(pos, pseudo);
  filter_legal(pos, pseudo, list);
}

void generate_legal_evasions(const Position& pos, MoveList& list) {
  if (!pos.in_check()) {
    list.size = 0;
    return;
  }
  const Color us = pos.side_to_move();
  const Bitboard checkers = pos.checkers();
  MoveList candidates;
  if (popcount(checkers) == 1) {
    const Square king = pos.king_square(us);
    const Square checker = lsb(checkers);
    const Bitboard allowed = square_bb(checker) | between_bb(king, checker);
    if (us == WHITE) {
      generate_pawn_moves<WHITE>(pos, candidates, false, allowed);
      generate_piece_moves<WHITE>(pos, candidates, false, allowed, false);
      generate_king_moves<WHITE>(pos, candidates);
    } else {
      generate_pawn_moves<BLACK>(pos, candidates, false, allowed);
      generate_piece_moves<BLACK>(pos, candidates, false, allowed, false);
      generate_king_moves<BLACK>(pos, candidates);
    }
  } else {
    // In double check only king moves can evade. They still need the
    // occupancy-aware king safety test in filter_legal.
    if (us == WHITE)
      generate_king_moves<WHITE>(pos, candidates);
    else
      generate_king_moves<BLACK>(pos, candidates);
  }
  filter_legal(pos, candidates, list);
}

template <Color Us>
void generate_pawn_quiets(const Position& pos, MoveList& list) {
  constexpr Bitboard Rank3 = Us == WHITE ? 0x0000000000FF0000ULL : 0x0000FF0000000000ULL;
  constexpr Bitboard PromoRank = Us == WHITE ? Rank8BB : Rank1BB;
  constexpr int Up = Us == WHITE ? 8 : -8;

  const Bitboard pawns = pos.pieces(Us, PAWN);
  const Bitboard empty = ~pos.occupied();
  const Bitboard single = (Us == WHITE ? shift_north(pawns) : shift_south(pawns)) & empty;
  Bitboard doubles = (Us == WHITE ? shift_north(single & Rank3) : shift_south(single & Rank3)) & empty;
  Bitboard quiet = single & ~PromoRank;

  while (quiet) {
    const Square to = pop_lsb(quiet);
    const Square from = static_cast<Square>(static_cast<int>(to) - Up);
    list.add(Move::make(from, to));
  }
  while (doubles) {
    const Square to = pop_lsb(doubles);
    const Square from = static_cast<Square>(static_cast<int>(to) - 2 * Up);
    list.add(Move::make(from, to, NO_PIECE_TYPE, MF_DOUBLE));
  }
}

template <Color Us, bool CheckKing>
void generate_piece_quiets(const Position& pos, MoveList& list) {
  const Bitboard empty = ~pos.occupied();
  const Bitboard occ = pos.occupied();

  Bitboard knights = pos.pieces(Us, KNIGHT);
  while (knights) {
    const Square from = pop_lsb(knights);
    Bitboard att = knight_attacks_bb(from) & empty;
    while (att) list.add(Move::make(from, pop_lsb(att)));
  }

  auto emit_slider = [&](Bitboard pieces, auto attacks_fn) {
    while (pieces) {
      const Square from = pop_lsb(pieces);
      Bitboard att = attacks_fn(from, occ) & empty;
      while (att) list.add(Move::make(from, pop_lsb(att)));
    }
  };

  emit_slider(pos.pieces(Us, BISHOP), bishop_attacks_bb);
  emit_slider(pos.pieces(Us, ROOK), rook_attacks_bb);
  emit_slider(pos.pieces(Us, QUEEN), queen_attacks_bb);

  const Square ksq = pos.king_square(Us);
  Bitboard katt = king_attacks_bb(ksq) & empty;
  while (katt) {
    const Square to = pop_lsb(katt);
    if constexpr (CheckKing) {
      if (pos.is_square_attacked(to, ~Us, occ)) continue;
    }
    list.add(Move::make(ksq, to));
  }

  if (!pos.in_check()) {
    if constexpr (Us == WHITE) {
      if ((pos.castling_rights() & WHITE_OO) && pos.piece_on(SQ_H1) == W_ROOK &&
          !(occ & (square_bb(SQ_F1) | square_bb(SQ_G1))) &&
          !pos.is_square_attacked(SQ_F1, BLACK, occ) && !pos.is_square_attacked(SQ_G1, BLACK, occ)) {
        list.add(Move::make(SQ_E1, SQ_G1, NO_PIECE_TYPE, MF_CASTLE));
      }
      if ((pos.castling_rights() & WHITE_OOO) && pos.piece_on(SQ_A1) == W_ROOK &&
          !(occ & (square_bb(SQ_D1) | square_bb(SQ_C1) | square_bb(SQ_B1))) &&
          !pos.is_square_attacked(SQ_D1, BLACK, occ) && !pos.is_square_attacked(SQ_C1, BLACK, occ)) {
        list.add(Move::make(SQ_E1, SQ_C1, NO_PIECE_TYPE, MF_CASTLE));
      }
    } else {
      if ((pos.castling_rights() & BLACK_OO) && pos.piece_on(SQ_H8) == B_ROOK &&
          !(occ & (square_bb(SQ_F8) | square_bb(SQ_G8))) &&
          !pos.is_square_attacked(SQ_F8, WHITE, occ) && !pos.is_square_attacked(SQ_G8, WHITE, occ)) {
        list.add(Move::make(SQ_E8, SQ_G8, NO_PIECE_TYPE, MF_CASTLE));
      }
      if ((pos.castling_rights() & BLACK_OOO) && pos.piece_on(SQ_A8) == B_ROOK &&
          !(occ & (square_bb(SQ_D8) | square_bb(SQ_C8) | square_bb(SQ_B8))) &&
          !pos.is_square_attacked(SQ_D8, WHITE, occ) && !pos.is_square_attacked(SQ_C8, WHITE, occ)) {
        list.add(Move::make(SQ_E8, SQ_C8, NO_PIECE_TYPE, MF_CASTLE));
      }
    }
  }
}

template <Color Us, bool CheckKing>
void generate_piece_captures(const Position& pos, MoveList& list) {
  const Bitboard targets = pos.pieces(~Us);
  const Bitboard occ = pos.occupied();

  Bitboard knights = pos.pieces(Us, KNIGHT);
  while (knights) {
    const Square from = pop_lsb(knights);
    Bitboard att = knight_attacks_bb(from) & targets;
    while (att) list.add(Move::make(from, pop_lsb(att), NO_PIECE_TYPE, MF_CAPTURE));
  }

  auto emit_slider = [&](Bitboard pieces, auto attacks_fn) {
    while (pieces) {
      const Square from = pop_lsb(pieces);
      Bitboard att = attacks_fn(from, occ) & targets;
      while (att) list.add(Move::make(from, pop_lsb(att), NO_PIECE_TYPE, MF_CAPTURE));
    }
  };

  emit_slider(pos.pieces(Us, BISHOP), bishop_attacks_bb);
  emit_slider(pos.pieces(Us, ROOK), rook_attacks_bb);
  emit_slider(pos.pieces(Us, QUEEN), queen_attacks_bb);

  const Square ksq = pos.king_square(Us);
  Bitboard katt = king_attacks_bb(ksq) & targets;
  while (katt) {
    const Square to = pop_lsb(katt);
    if constexpr (CheckKing) {
      if (pos.is_square_attacked(to, ~Us, occ)) continue;
    }
    list.add(Move::make(ksq, to, NO_PIECE_TYPE, MF_CAPTURE));
  }
}

void generate_legal_noisy(const Position& pos, MoveList& list) {
  if (pos.checkers() == 0) {
    list.size = 0;
    if (pos.side_to_move() == WHITE) {
      generate_pawn_moves<WHITE>(pos, list, true);
      generate_piece_captures<WHITE, true>(pos, list);
      generate_quiet_promotions<WHITE>(pos, list);
    } else {
      generate_pawn_moves<BLACK>(pos, list, true);
      generate_piece_captures<BLACK, true>(pos, list);
      generate_quiet_promotions<BLACK>(pos, list);
    }
    if (list.size > 0) {
      const Bitboard pinned = pos.blockers_for_king();
      if (pinned || pos.ep_square() != SQ_NONE) {
        const Square king = pos.king_square(pos.side_to_move());
        int kept = 0;
        for (int i = 0; i < list.size; ++i) {
          const Move m = list.moves[i];
          if ((pinned & square_bb(m.from())) && !(line_bb(king, m.from()) & square_bb(m.to()))) continue;
          if (m.is_ep() && leaves_king_in_check(const_cast<Position&>(pos), m)) continue;
          list.moves[kept++] = m;
        }
        list.size = kept;
      }
    }
    return;
  }
  MoveList pseudo;
  generate_noisy(pos, pseudo);
  filter_legal(pos, pseudo, list);
}

void generate_legal_quiets(const Position& pos, MoveList& list) {
  if (pos.checkers() == 0) {
    list.size = 0;
    if (pos.side_to_move() == WHITE) {
      generate_pawn_quiets<WHITE>(pos, list);
      generate_piece_quiets<WHITE, true>(pos, list);
    } else {
      generate_pawn_quiets<BLACK>(pos, list);
      generate_piece_quiets<BLACK, true>(pos, list);
    }
    const Bitboard pinned = pos.blockers_for_king();
    if (pinned) {
      const Square king = pos.king_square(pos.side_to_move());
      int kept = 0;
      for (int i = 0; i < list.size; ++i) {
        const Move m = list.moves[i];
        if ((pinned & square_bb(m.from())) && !(line_bb(king, m.from()) & square_bb(m.to()))) continue;
        list.moves[kept++] = m;
      }
      list.size = kept;
    }
    return;
  }
  MoveList pseudo;
  if (pos.side_to_move() == WHITE) {
    generate_pawn_quiets<WHITE>(pos, pseudo);
    generate_piece_quiets<WHITE, false>(pos, pseudo);
  } else {
    generate_pawn_quiets<BLACK>(pos, pseudo);
    generate_piece_quiets<BLACK, false>(pos, pseudo);
  }
  filter_legal(pos, pseudo, list);
}

template <Color Us>
void generate_piece_quiets_threats(const Position& pos, MoveList& list, Bitboard enemy_attacks) {
  const Bitboard occ = pos.occupied();
  const Bitboard empty = ~occ;

  Bitboard knights = pos.pieces(Us, KNIGHT);
  while (knights) {
    const Square from = pop_lsb(knights);
    Bitboard att = knight_attacks_bb(from) & empty;
    while (att) list.add(Move::make(from, pop_lsb(att)));
  }

  auto emit_slider = [&](Bitboard pieces, auto attacks_fn) {
    while (pieces) {
      const Square from = pop_lsb(pieces);
      Bitboard att = attacks_fn(from, occ) & empty;
      while (att) list.add(Move::make(from, pop_lsb(att)));
    }
  };

  emit_slider(pos.pieces(Us, BISHOP), bishop_attacks_bb);
  emit_slider(pos.pieces(Us, ROOK), rook_attacks_bb);
  emit_slider(pos.pieces(Us, QUEEN), queen_attacks_bb);

  // Caller guarantees !pos.in_check(), so enemy_attacks is exact for king quiet moves and castling.
  const Square ksq = pos.king_square(Us);
  Bitboard katt = king_attacks_bb(ksq) & empty & ~enemy_attacks;
  while (katt) list.add(Move::make(ksq, pop_lsb(katt)));

  if constexpr (Us == WHITE) {
    if ((pos.castling_rights() & WHITE_OO) && pos.piece_on(SQ_H1) == W_ROOK &&
        !((occ | enemy_attacks) & (square_bb(SQ_F1) | square_bb(SQ_G1)))) {
      list.add(Move::make(SQ_E1, SQ_G1, NO_PIECE_TYPE, MF_CASTLE));
    }
    if ((pos.castling_rights() & WHITE_OOO) && pos.piece_on(SQ_A1) == W_ROOK &&
        !(occ & (square_bb(SQ_D1) | square_bb(SQ_C1) | square_bb(SQ_B1))) &&
        !(enemy_attacks & (square_bb(SQ_D1) | square_bb(SQ_C1)))) {
      list.add(Move::make(SQ_E1, SQ_C1, NO_PIECE_TYPE, MF_CASTLE));
    }
  } else {
    if ((pos.castling_rights() & BLACK_OO) && pos.piece_on(SQ_H8) == B_ROOK &&
        !((occ | enemy_attacks) & (square_bb(SQ_F8) | square_bb(SQ_G8)))) {
      list.add(Move::make(SQ_E8, SQ_G8, NO_PIECE_TYPE, MF_CASTLE));
    }
    if ((pos.castling_rights() & BLACK_OOO) && pos.piece_on(SQ_A8) == B_ROOK &&
        !(occ & (square_bb(SQ_D8) | square_bb(SQ_C8) | square_bb(SQ_B8))) &&
        !(enemy_attacks & (square_bb(SQ_D8) | square_bb(SQ_C8)))) {
      list.add(Move::make(SQ_E8, SQ_C8, NO_PIECE_TYPE, MF_CASTLE));
    }
  }
}

void generate_legal_quiets_with_threats(const Position& pos, MoveList& list, Bitboard enemy_attacks) {
  list.size = 0;
  if (pos.side_to_move() == WHITE) {
    generate_pawn_quiets<WHITE>(pos, list);
    generate_piece_quiets_threats<WHITE>(pos, list, enemy_attacks);
  } else {
    generate_pawn_quiets<BLACK>(pos, list);
    generate_piece_quiets_threats<BLACK>(pos, list, enemy_attacks);
  }
  if (list.size > 0) {
    const Bitboard pinned = pos.blockers_for_king();
    if (pinned) {
      const Square king = pos.king_square(pos.side_to_move());
      int kept = 0;
      for (int i = 0; i < list.size; ++i) {
        const Move m = list.moves[i];
        if ((pinned & square_bb(m.from())) && !(line_bb(king, m.from()) & square_bb(m.to()))) continue;
        list.moves[kept++] = m;
      }
      list.size = kept;
    }
  }
}

bool is_legal_move(const Position& pos, Move m) {
  if (!m || (m.raw & ~Move::kEncodingMask) != 0) return false;
  const int flags = m.flags();
  if (flags & ~(MF_CAPTURE | MF_DOUBLE | MF_EP | MF_CASTLE | MF_PROMO)) return false;

  const Color us = pos.side_to_move();
  const Color them = ~us;
  const Square from = m.from();
  const Square to = m.to();
  if (from == to) return false;

  const Piece pc = pos.piece_on(from);
  if (pc == NO_PIECE || color_of(pc) != us) return false;
  const PieceType pt = type_of(pc);
  const Piece dst = pos.piece_on(to);
  if (dst != NO_PIECE && (color_of(dst) == us || type_of(dst) == KING)) return false;

  const bool is_cap = (flags & MF_CAPTURE) != 0;
  const bool is_ep = (flags & MF_EP) != 0;
  const bool is_promo = (flags & MF_PROMO) != 0;
  const bool is_double = (flags & MF_DOUBLE) != 0;
  const bool is_castle = (flags & MF_CASTLE) != 0;

  if (!is_promo && m.promotion() != NO_PIECE_TYPE) return false;
  if (is_promo) {
    const PieceType pr = m.promotion();
    if (pr < KNIGHT || pr > QUEEN) return false;
  }

  if (is_castle) {
    if (pt != KING || flags != MF_CASTLE || pos.in_check()) return false;
    const Bitboard occ = pos.occupied();
    if (us == WHITE) {
      if (from != SQ_E1) return false;
      if (to == SQ_G1) {
        return (pos.castling_rights() & WHITE_OO) && pos.piece_on(SQ_H1) == W_ROOK &&
               !(occ & (square_bb(SQ_F1) | square_bb(SQ_G1))) &&
               !pos.is_square_attacked(SQ_E1, BLACK, occ) && !pos.is_square_attacked(SQ_F1, BLACK, occ) &&
               !pos.is_square_attacked(SQ_G1, BLACK, occ);
      }
      if (to == SQ_C1) {
        return (pos.castling_rights() & WHITE_OOO) && pos.piece_on(SQ_A1) == W_ROOK &&
               !(occ & (square_bb(SQ_D1) | square_bb(SQ_C1) | square_bb(SQ_B1))) &&
               !pos.is_square_attacked(SQ_E1, BLACK, occ) && !pos.is_square_attacked(SQ_D1, BLACK, occ) &&
               !pos.is_square_attacked(SQ_C1, BLACK, occ);
      }
      return false;
    } else {
      if (from != SQ_E8) return false;
      if (to == SQ_G8) {
        return (pos.castling_rights() & BLACK_OO) && pos.piece_on(SQ_H8) == B_ROOK &&
               !(occ & (square_bb(SQ_F8) | square_bb(SQ_G8))) &&
               !pos.is_square_attacked(SQ_E8, WHITE, occ) && !pos.is_square_attacked(SQ_F8, WHITE, occ) &&
               !pos.is_square_attacked(SQ_G8, WHITE, occ);
      }
      if (to == SQ_C8) {
        return (pos.castling_rights() & BLACK_OOO) && pos.piece_on(SQ_A8) == B_ROOK &&
               !(occ & (square_bb(SQ_D8) | square_bb(SQ_C8) | square_bb(SQ_B8))) &&
               !pos.is_square_attacked(SQ_E8, WHITE, occ) && !pos.is_square_attacked(SQ_D8, WHITE, occ) &&
               !pos.is_square_attacked(SQ_C8, WHITE, occ);
      }
      return false;
    }
  }

  if (is_ep) {
    if (pt != PAWN || flags != (MF_CAPTURE | MF_EP) || dst != NO_PIECE || to != pos.ep_square()) return false;
    if (!(pawn_attacks_bb(them, to) & square_bb(from))) return false;
    return !leaves_king_in_check(const_cast<Position&>(pos), m);
  }

  if (is_cap != (dst != NO_PIECE)) return false;

  if (pt == PAWN) {
    const int up = (us == WHITE) ? 8 : -8;
    const bool promo_rank = (us == WHITE) ? (rank_of(to) == 7) : (rank_of(to) == 0);
    if (is_promo != promo_rank) return false;
    if (is_cap) {
      if (is_double) return false;
      if (!(pawn_attacks_bb(us, from) & square_bb(to))) return false;
    } else if (is_double) {
      if (is_promo) return false;
      const int start_rank = (us == WHITE) ? 1 : 6;
      if (rank_of(from) != start_rank || static_cast<int>(to) != static_cast<int>(from) + 2 * up) return false;
      if (pos.piece_on(static_cast<Square>(static_cast<int>(from) + up)) != NO_PIECE) return false;
    } else {
      if (static_cast<int>(to) != static_cast<int>(from) + up) return false;
    }
  } else {
    if (is_promo || is_double) return false;
    const Bitboard to_bb = square_bb(to);
    switch (pt) {
      case KNIGHT:
        if (!(knight_attacks_bb(from) & to_bb)) return false;
        break;
      case BISHOP:
        if (!(bishop_attacks_bb(from, pos.occupied()) & to_bb)) return false;
        break;
      case ROOK:
        if (!(rook_attacks_bb(from, pos.occupied()) & to_bb)) return false;
        break;
      case QUEEN:
        if (!(queen_attacks_bb(from, pos.occupied()) & to_bb)) return false;
        break;
      case KING:
        if (!(king_attacks_bb(from) & to_bb)) return false;
        return legal_king_move(pos, m);
      default:
        return false;
    }
  }

  const Square king = pos.king_square(us);
  const Bitboard checkers = pos.checkers();
  if (checkers) {
    if (popcount(checkers) >= 2) return false;
    const Square checker = lsb(checkers);
    const Bitboard evasion_mask = square_bb(checker) | between_bb(king, checker);
    if (!(evasion_mask & square_bb(to))) return false;
  }
  const Bitboard pinned = pos.blockers_for_king();
  if ((pinned & square_bb(from)) && !(line_bb(king, from) & square_bb(to))) return false;
  return true;
}

std::string move_to_uci(Move m) {
  std::string s = square_to_string(m.from()) + square_to_string(m.to());
  if (m.is_promotion()) {
    const char chars[] = "pnbrqk";
    s += chars[m.promotion()];
  }
  return s;
}

Move parse_uci_move(const Position& pos, const std::string& uci) {
  if (uci.size() < 4) return Move{};
  Square from = string_to_square(uci.substr(0, 2));
  Square to = string_to_square(uci.substr(2, 2));
  PieceType promo = NO_PIECE_TYPE;
  if (uci.size() >= 5) {
    switch (uci[4]) {
      case 'n': case 'N': promo = KNIGHT; break;
      case 'b': case 'B': promo = BISHOP; break;
      case 'r': case 'R': promo = ROOK; break;
      case 'q': case 'Q': promo = QUEEN; break;
      default: break;
    }
  }
  MoveList list;
  generate_legal(pos, list);
  for (int i = 0; i < list.size; ++i) {
    Move m = list.moves[i];
    if (m.from() == from && m.to() == to) {
      if (!m.is_promotion() || m.promotion() == promo) return m;
    }
  }
  return Move{};
}

}  // namespace nsce

#include "nsce/nnue.hpp"

#include "nsce/board.hpp"
#include "nsce/eval.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif
#if defined(__AVX2__) || defined(__wasm_simd128__)
#define NSCE_SIMD_KERNELS 1
#endif

namespace nsce {
namespace {

#if !defined(NSCE_PER2_ONLY)
constexpr int PieceValue[6] = {100, 320, 330, 500, 900, 0};

constexpr int PST[6][64] = {
    {0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10, 5,5,10,25,25,10,5,5,
     0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5, 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0},
    {-50,-40,-30,-30,-30,-30,-40,-50,-40,-20,0,0,0,0,-20,-40,-30,0,10,15,15,10,0,-30,-30,5,15,20,20,15,5,-30,
     -30,0,15,20,20,15,0,-30,-30,5,10,15,15,10,5,-30,-40,-20,0,5,5,0,-20,-40,-50,-40,-30,-30,-30,-30,-40,-50},
    {-20,-10,-10,-10,-10,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,10,10,5,0,-10,-10,5,5,10,10,5,5,-10,
     -10,0,10,10,10,10,0,-10,-10,10,10,10,10,10,10,-10,-10,5,0,0,0,0,5,-10,-20,-10,-10,-10,-10,-10,-10,-20},
    {0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
     -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0},
    {-20,-10,-10,-5,-5,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,5,5,5,0,-10,-5,0,5,5,5,5,0,-5,
     0,0,5,5,5,5,0,-5,-10,5,5,5,5,5,0,-10,-10,0,5,0,0,0,0,-10,-20,-10,-10,-5,-5,-10,-10,-20},
    {-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,
     -20,-30,-30,-40,-40,-30,-30,-20,-10,-20,-20,-20,-20,-20,-20,-10,20,20,0,0,0,0,20,20,20,30,10,0,0,10,30,20}};

int16_t clamp_i16(int v) {
  return static_cast<int16_t>(std::clamp(v, -32768, 32767));
}

#if defined(__AVX2__)
inline void acc_add_avx(int16_t* acc, const int16_t* col) {
  for (int h = 0; h < NnueNet::kHidden; h += 16) {
    __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + h));
    __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + h));
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc + h), _mm256_adds_epi16(a, b));
  }
}

inline void acc_sub_avx(int16_t* acc, const int16_t* col) {
  for (int h = 0; h < NnueNet::kHidden; h += 16) {
    __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + h));
    __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + h));
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc + h), _mm256_subs_epi16(a, b));
  }
}

inline int32_t hsum_epi32(__m256i sum32) {
  __m128i lo = _mm256_castsi256_si128(sum32);
  __m128i hi = _mm256_extracti128_si256(sum32, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

inline int32_t affine_avx(const int16_t* acc, const int16_t* w1, int32_t bias) {
  __m256i sum32 = _mm256_setzero_si256();
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vmax = _mm256_set1_epi16(static_cast<int16_t>(127 * NnueNet::kWeightScale));
  for (int h = 0; h < NnueNet::kHidden; h += 16) {
    __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + h));
    x = _mm256_min_epi16(_mm256_max_epi16(x, zero), vmax);
    __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + h));
    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(x, w));
  }
  return bias + hsum_epi32(sum32);
}

inline int32_t affine_dual_avx(const int16_t* own, const int16_t* opp, const int16_t* w1, int32_t bias) {
  __m256i sum32 = _mm256_setzero_si256();
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vmax = _mm256_set1_epi16(static_cast<int16_t>(127 * NnueNet::kWeightScale));
  const int16_t* w_opp = w1 + NnueNet::kHidden;
  for (int h = 0; h < NnueNet::kHidden; h += 16) {
    __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(own + h));
    x0 = _mm256_min_epi16(_mm256_max_epi16(x0, zero), vmax);
    __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(opp + h));
    x1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), vmax);
    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + h))));
    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_opp + h))));
  }
  return bias + hsum_epi32(sum32);
}

inline void per1_acc_add2(int16_t* acc_w, int16_t* acc_b, const int16_t* col_w, const int16_t* col_b,
                         int n) {
  for (int h = 0; h < n; h += 16) {
    __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_w + h));
    __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_b + h));
    __m256i cw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_w + h));
    __m256i cb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_b + h));
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_w + h), _mm256_adds_epi16(aw, cw));
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_b + h), _mm256_adds_epi16(ab, cb));
  }
}

inline void per1_acc_sub2(int16_t* acc_w, int16_t* acc_b, const int16_t* col_w, const int16_t* col_b,
                         int n) {
  for (int h = 0; h < n; h += 16) {
    __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_w + h));
    __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_b + h));
    __m256i cw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_w + h));
    __m256i cb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_b + h));
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_w + h), _mm256_subs_epi16(aw, cw));
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_b + h), _mm256_subs_epi16(ab, cb));
  }
}

inline int64_t hsum_epi64(__m256i sum64) {
  const __m128i lo = _mm256_castsi256_si128(sum64);
  const __m128i hi = _mm256_extracti128_si256(sum64, 1);
  const __m128i s = _mm_add_epi64(lo, hi);
  return _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
}

// a[i] is a CReLU/SCReLU activation; int16 weights. 8-wide mullo, widen to i64
// (even 16 * 255^2 * 32767 overflows i32).
inline int64_t per1_dot_i16(const int32_t* a, const int16_t* w, int n) {
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 8) {
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    const __m256i wv = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    const __m256i p = _mm256_mullo_epi32(av, wv);
    acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p)));
    acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p, 1)));
  }
  return hsum_epi64(acc);
}

inline int64_t hsum_epi32_wide(__m256i sum32) {
  const __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
  const __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
  return hsum_epi64(_mm256_add_epi64(lo, hi));
}

// sum of x[i]^2 * w[i] for x already clamped to [0, qa], qa <= 255, |w| <= 127.
// x * w then fits int16 (255 * 127 = 32385), and madd squares it in one step.
// A 32-bit lane takes n / 16 terms of at most 2 * 255 * 32385, so n <= 1024
// stays below 2^31. Wider inputs are split by the caller.
inline int64_t per1_sq_dot(const int16_t* x, const int16_t* w, int n) {
  __m256i sum = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 16) {
    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(xv, wv), xv));
  }
  return hsum_epi32_wide(sum);
}

// Same sum straight from an accumulator: clamps to [0, qa] on the way.
inline int64_t per1_screlu_dot(const int16_t* acc, const int16_t* w, int n, int qa) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vqa = _mm256_set1_epi16(static_cast<int16_t>(qa));
  __m256i sum = zero;
  for (int i = 0; i < n; i += 16) {
    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    xv = _mm256_min_epi16(_mm256_max_epi16(xv, zero), vqa);
    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(xv, wv), xv));
  }
  return hsum_epi32_wide(sum);
}

inline void per1_clamp(const int16_t* acc, int16_t* out, int n, int qa) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vqa = _mm256_set1_epi16(static_cast<int16_t>(qa));
  for (int i = 0; i < n; i += 16) {
    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + i),
                       _mm256_min_epi16(_mm256_max_epi16(xv, zero), vqa));
  }
}
#elif defined(__wasm_simd128__)
// WASM SIMD128 versions of the AVX2 kernels: same names, same integer results,
// 8 int16 lanes per vector instead of 16.
inline v128_t ld(const void* p) { return wasm_v128_load(p); }
inline void st(void* p, v128_t v) { wasm_v128_store(p, v); }

inline void acc_add_avx(int16_t* acc, const int16_t* col) {
  for (int h = 0; h < NnueNet::kHidden; h += 8) st(acc + h, wasm_i16x8_add_sat(ld(acc + h), ld(col + h)));
}
inline void acc_sub_avx(int16_t* acc, const int16_t* col) {
  for (int h = 0; h < NnueNet::kHidden; h += 8) st(acc + h, wasm_i16x8_sub_sat(ld(acc + h), ld(col + h)));
}
inline int32_t hsum_i32x4(v128_t s) {
  return wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) +
         wasm_i32x4_extract_lane(s, 2) + wasm_i32x4_extract_lane(s, 3);
}
inline int64_t hsum_i32x4_wide(v128_t s) {
  return static_cast<int64_t>(wasm_i32x4_extract_lane(s, 0)) + wasm_i32x4_extract_lane(s, 1) +
         static_cast<int64_t>(wasm_i32x4_extract_lane(s, 2)) + wasm_i32x4_extract_lane(s, 3);
}
inline int32_t affine_avx(const int16_t* acc, const int16_t* w1, int32_t bias) {
  v128_t sum = wasm_i32x4_splat(0);
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vmax = wasm_i16x8_splat(static_cast<int16_t>(127 * NnueNet::kWeightScale));
  for (int h = 0; h < NnueNet::kHidden; h += 8) {
    v128_t x = wasm_i16x8_min(wasm_i16x8_max(ld(acc + h), zero), vmax);
    sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(x, ld(w1 + h)));
  }
  return bias + hsum_i32x4(sum);
}
inline int32_t affine_dual_avx(const int16_t* own, const int16_t* opp, const int16_t* w1, int32_t bias) {
  v128_t sum = wasm_i32x4_splat(0);
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vmax = wasm_i16x8_splat(static_cast<int16_t>(127 * NnueNet::kWeightScale));
  const int16_t* w_opp = w1 + NnueNet::kHidden;
  for (int h = 0; h < NnueNet::kHidden; h += 8) {
    v128_t x0 = wasm_i16x8_min(wasm_i16x8_max(ld(own + h), zero), vmax);
    v128_t x1 = wasm_i16x8_min(wasm_i16x8_max(ld(opp + h), zero), vmax);
    sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(x0, ld(w1 + h)));
    sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(x1, ld(w_opp + h)));
  }
  return bias + hsum_i32x4(sum);
}
inline void per1_acc_add2(int16_t* acc_w, int16_t* acc_b, const int16_t* col_w, const int16_t* col_b, int n) {
  for (int h = 0; h < n; h += 8) {
    st(acc_w + h, wasm_i16x8_add_sat(ld(acc_w + h), ld(col_w + h)));
    st(acc_b + h, wasm_i16x8_add_sat(ld(acc_b + h), ld(col_b + h)));
  }
}
inline void per1_acc_sub2(int16_t* acc_w, int16_t* acc_b, const int16_t* col_w, const int16_t* col_b, int n) {
  for (int h = 0; h < n; h += 8) {
    st(acc_w + h, wasm_i16x8_sub_sat(ld(acc_w + h), ld(col_w + h)));
    st(acc_b + h, wasm_i16x8_sub_sat(ld(acc_b + h), ld(col_b + h)));
  }
}
inline int64_t per1_dot_i16(const int32_t* a, const int16_t* w, int n) {
  v128_t acc = wasm_i64x2_splat(0);
  for (int i = 0; i < n; i += 4) {
    const v128_t wv = wasm_i32x4_extend_low_i16x8(wasm_v128_load64_zero(w + i));
    const v128_t p = wasm_i32x4_mul(ld(a + i), wv);
    acc = wasm_i64x2_add(acc, wasm_i64x2_extend_low_i32x4(p));
    acc = wasm_i64x2_add(acc, wasm_i64x2_extend_high_i32x4(p));
  }
  return wasm_i64x2_extract_lane(acc, 0) + wasm_i64x2_extract_lane(acc, 1);
}
inline int64_t per1_sq_dot(const int16_t* x, const int16_t* w, int n) {
  v128_t sum = wasm_i32x4_splat(0);
  for (int i = 0; i < n; i += 8) {
    const v128_t xv = ld(x + i);
    sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(wasm_i16x8_mul(xv, ld(w + i)), xv));
  }
  return hsum_i32x4_wide(sum);
}
inline int64_t per1_screlu_dot(const int16_t* acc, const int16_t* w, int n, int qa) {
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vqa = wasm_i16x8_splat(static_cast<int16_t>(qa));
  v128_t sum = wasm_i32x4_splat(0);
  for (int i = 0; i < n; i += 8) {
    const v128_t xv = wasm_i16x8_min(wasm_i16x8_max(ld(acc + i), zero), vqa);
    sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(wasm_i16x8_mul(xv, ld(w + i)), xv));
  }
  return hsum_i32x4_wide(sum);
}
inline void per1_clamp(const int16_t* acc, int16_t* out, int n, int qa) {
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vqa = wasm_i16x8_splat(static_cast<int16_t>(qa));
  for (int i = 0; i < n; i += 8) st(out + i, wasm_i16x8_min(wasm_i16x8_max(ld(acc + i), zero), vqa));
}
#endif

bool fits_sq_kernel(const std::vector<int16_t>& weights, int qa) {
  if (qa > 255) return false;
  for (int16_t w : weights)
    if (w < -127 || w > 127) return false;
  return true;
}
#endif

}  // namespace

int halfkp_king_bucket(Color perspective, Square king) {
  int oriented = perspective == WHITE ? static_cast<int>(king) : (static_cast<int>(king) ^ 56);
  return (rank_of(static_cast<Square>(oriented)) / 2) * 4 + file_of(static_cast<Square>(oriented)) / 2;
}

int halfkp_feature(Color perspective, int king_bucket, Piece pc, Square sq) {
  int oriented_sq = perspective == WHITE ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
  const int oriented_pc =
      perspective == BLACK ? static_cast<int>(pc) + (pc < 6 ? 6 : -6) : static_cast<int>(pc);
  return king_bucket * NnueNet::kFeatures + oriented_pc * 64 + oriented_sq;
}

int kat_king_bucket(Color perspective, Square king, int& mirror) {
  int oriented = perspective == WHITE ? static_cast<int>(king) : (static_cast<int>(king) ^ 56);
  mirror = 0;
  if (file_of(static_cast<Square>(oriented)) < 4) {
    mirror = 7;
    oriented ^= 7;
  }
  return rank_of(static_cast<Square>(oriented)) * 4 + (file_of(static_cast<Square>(oriented)) - 4);
}

int kat_feature(Color perspective, int king_bucket, int mirror, Piece pc, Square sq) {
  int oriented_sq = perspective == WHITE ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
  oriented_sq ^= mirror;
  const int oriented_pc =
      perspective == BLACK ? static_cast<int>(pc) + (pc < 6 ? 6 : -6) : static_cast<int>(pc);
  return king_bucket * NnueNet::kFeatures + oriented_pc * 64 + oriented_sq;
}

void kat_threats(const Position& pos, Color stm, int threats[NnueNet::kThreatDim]) {
  const Bitboard our_attacks = pos.attacks(stm);
  const Bitboard their_attacks = pos.attacks(~stm);
  for (int pt = 0; pt < 6; ++pt) {
    threats[pt] = popcount(pos.pieces(stm, static_cast<PieceType>(pt)) & their_attacks);
    threats[6 + pt] = popcount(pos.pieces(~stm, static_cast<PieceType>(pt)) & our_attacks);
  }
}

Nnue& Nnue::instance() {
  static Nnue n;
  return n;
}

bool Nnue::load_default_from_hce() {
#if defined(NSCE_PER2_ONLY)
  return false;
#else
  NnueNet next{};
  const int H = NnueNet::kHidden;
  for (int pc = 0; pc < 12; ++pc) {
    PieceType pt = type_of(static_cast<Piece>(pc));
    Color c = color_of(static_cast<Piece>(pc));
    for (int sq = 0; sq < 64; ++sq) {
      int pst_sq = (c == WHITE) ? sq : (sq ^ 56);
      int val = PieceValue[pt] + PST[pt][pst_sq];
      if (c == BLACK) val = -val;
      for (int h = 0; h < H; ++h) {
        int w = (val * NnueNet::kWeightScale) / H;
        w += ((h * 17 + sq * 3 + pc) & 7) - 3;
        next.w0[pc * 64 + sq][h] = clamp_i16(w);
      }
    }
  }
  for (int h = 0; h < H; ++h) {
    next.b0[h] = 0;
    next.w1[h] = clamp_i16(NnueNet::kWeightScale);
  }
  next.b1 = 0;
  next.loaded = true;
  net_ = std::move(next);
  set_enabled(enabled_);
  return true;
#endif
}

namespace {
uint64_t next_nnue_serial() {
  static std::atomic<uint64_t> serials{0};
  return ++serials;
}

bool read_file_exact(std::FILE* f, void* dst, std::size_t n) {
  return n == 0 || std::fread(dst, 1, n, f) == n;
}

bool get_file_size(std::FILE* f, uint64_t& out) {
  if (std::fseek(f, 0, SEEK_END) != 0) return false;
  const long sz = std::ftell(f);
  if (sz < 0) return false;
  if (std::fseek(f, 0, SEEK_SET) != 0) return false;
  out = static_cast<uint64_t>(sz);
  return true;
}
}  // namespace

bool Nnue::load(const std::string& path) {
  if (!load_impl(path)) return false;
  net_.serial = next_nnue_serial();
  return true;
}

bool Nnue::load_from_memory(const uint8_t* data, std::size_t size) {
  if (!data || size < 8 || std::memcmp(data, "NSCEPER2", 8) != 0) return false;
  if (!load_per2_bytes(data + 8, size - 8)) return false;
  net_.serial = next_nnue_serial();
  return true;
}

bool Nnue::load_impl(const std::string& path) {
  std::FILE* in = std::fopen(path.c_str(), "rb");
  if (!in) return false;
  struct FileCloser {
    std::FILE* f;
    ~FileCloser() {
      if (f) std::fclose(f);
    }
  } closer{in};
  uint64_t file_size = 0;
  if (!get_file_size(in, file_size) || file_size < 8) return false;
  char magic[8]{};
  if (!read_file_exact(in, magic, 8)) return false;
  if (std::strncmp(magic, "NSCEPER2", 8) == 0) return load_per2(in, file_size);
#if defined(NSCE_PER2_ONLY)
  return false;
#else
  if (std::strncmp(magic, "NSCEPER1", 8) == 0) {
    int32_t hidden = 0, features = 0, buckets = 0, l2 = 0, l3 = 0, qa = 0, qb = 0, scale = 0;
    if (!read_file_exact(in, &hidden, 4) || !read_file_exact(in, &features, 4) ||
        !read_file_exact(in, &buckets, 4) || !read_file_exact(in, &l2, 4) ||
        !read_file_exact(in, &l3, 4) || !read_file_exact(in, &qa, 4) ||
        !read_file_exact(in, &qb, 4) || !read_file_exact(in, &scale, 4))
      return false;
    if (features != NnueNet::kFeatures || qa <= 0 || qb <= 0 || scale <= 0) return false;
    // Simple and HL take any accumulator width the AVX2 kernels can step over.
    const bool width_ok = hidden >= 16 && hidden <= NnueNet::kPer1MaxFt && hidden % 16 == 0;
    const bool simple = (width_ok && l2 == 0 && l3 == 0 &&
                         (buckets == 0 || buckets == NnueNet::kPer1Buckets));
    const bool hl = (width_ok && buckets == 0 && l2 == NnueNet::kPer1Hl && l3 == 1);
    const bool mlp = (hidden == NnueNet::kPer1Hidden && buckets == NnueNet::kPer1Buckets &&
                      l2 == NnueNet::kPer1L2 && l3 == NnueNet::kPer1L3);
    if (!simple && !hl && !mlp) return false;
    const int out_buckets = simple && buckets > 0 ? buckets : 1;
    const uint64_t expected_size =
        simple
            ? (8 + 8 * 4 + static_cast<uint64_t>(features) * hidden * 2 +
               static_cast<uint64_t>(hidden) * 2 +
               static_cast<uint64_t>(out_buckets) * (2 * hidden) * 2 +
               static_cast<uint64_t>(out_buckets) * 4)
            : hl
            ? (8 + 8 * 4 + static_cast<uint64_t>(features) * hidden * 2 +
               static_cast<uint64_t>(hidden) * 2 +
               static_cast<uint64_t>(NnueNet::kPer1Hl) * (2 * hidden) * 2 +
               static_cast<uint64_t>(NnueNet::kPer1Hl) * 4 +
               static_cast<uint64_t>(NnueNet::kPer1Hl) * 2 + 4)
            : (8 + 8 * 4 + static_cast<uint64_t>(features) * hidden * 2 +
               static_cast<uint64_t>(hidden) * 2 +
               static_cast<uint64_t>(buckets) * l2 * hidden * 2 +
               static_cast<uint64_t>(buckets) * l2 * 4 +
               static_cast<uint64_t>(buckets) * l3 * (2 * l2) * 2 +
               static_cast<uint64_t>(buckets) * l3 * 4 +
               static_cast<uint64_t>(buckets) * (2 * l3) * 2 +
               static_cast<uint64_t>(buckets) * 4);
    if (file_size != expected_size) return false;
    NnueNet next{};
    next.per1 = true;
    next.per1_simple = simple;
    next.per1_hl = hl;
    next.per1_ft = hidden;
    next.per1_qa = qa;
    next.per1_qb = qb;
    next.per1_scale = scale;
    next.per1_w0.resize(static_cast<std::size_t>(features) * hidden);
    bool ok = read_file_exact(in, next.per1_w0.data(), next.per1_w0.size() * 2) &&
              read_file_exact(in, next.per1_b0.data(), static_cast<std::size_t>(hidden) * 2);
    if (ok && simple) {
      next.per1_out_buckets = out_buckets;
      next.per1_simple_w1.resize(static_cast<std::size_t>(out_buckets) * 2 * hidden);
      ok = read_file_exact(in, next.per1_simple_w1.data(), next.per1_simple_w1.size() * 2) &&
           read_file_exact(in, next.per1_simple_b1.data(), static_cast<std::size_t>(out_buckets) * 4);
      if (ok) next.per1_fast = fits_sq_kernel(next.per1_simple_w1, qa);
    } else if (ok && hl) {
      next.per1_hl_w1.resize(static_cast<std::size_t>(NnueNet::kPer1Hl) * 2 * hidden);
      ok = read_file_exact(in, next.per1_hl_w1.data(), next.per1_hl_w1.size() * 2) &&
           read_file_exact(in, next.per1_hl_b1.data(), NnueNet::kPer1Hl * 4) &&
           read_file_exact(in, next.per1_hl_w2.data(), NnueNet::kPer1Hl * 2) &&
           read_file_exact(in, &next.per1_hl_b2, 4);
      if (ok) next.per1_fast = fits_sq_kernel(next.per1_hl_w1, qa);
    } else if (ok) {
      for (int b = 0; ok && b < NnueNet::kPer1Buckets; ++b)
        for (int j = 0; ok && j < NnueNet::kPer1L2; ++j)
          ok = read_file_exact(in, next.per1_l1w[b][j].data(), NnueNet::kPer1Hidden * 2);
      ok = ok && read_file_exact(in, next.per1_l1b.data(), NnueNet::kPer1Buckets * NnueNet::kPer1L2 * 4);
      for (int b = 0; ok && b < NnueNet::kPer1Buckets; ++b)
        for (int j = 0; ok && j < NnueNet::kPer1L3; ++j)
          ok = read_file_exact(in, next.per1_l2w[b][j].data(), NnueNet::kPer1L2Act * 2);
      ok = ok && read_file_exact(in, next.per1_l2b.data(), NnueNet::kPer1Buckets * NnueNet::kPer1L3 * 4);
      for (int b = 0; ok && b < NnueNet::kPer1Buckets; ++b)
        ok = read_file_exact(in, next.per1_l3w[b].data(), NnueNet::kPer1L3Act * 2);
      ok = ok && read_file_exact(in, next.per1_l3b.data(), NnueNet::kPer1Buckets * 4);
    }
    if (!ok) return false;
    next.loaded = true;
    net_ = std::move(next);
    set_enabled(enabled_);
    return true;
  }
  const bool kat = std::strncmp(magic, "NSCEKAT1", 8) == 0;
  const bool halfkp = std::strncmp(magic, "NSCEHFKP", 8) == 0;
  if (!kat && !halfkp && std::strncmp(magic, "NSCENNUE", 8) != 0) return false;
  int32_t hidden = 0, features = 0;
  if (!read_file_exact(in, &features, 4) || !read_file_exact(in, &hidden, 4)) return false;
  const int expected_features =
      kat ? NnueNet::kKatFeatures : halfkp ? NnueNet::kHalfKpFeatures : NnueNet::kFeatures;
  if (features != expected_features || hidden != NnueNet::kHidden) return false;
  int32_t threat_dim = 0;
  if (kat) {
    if (!read_file_exact(in, &threat_dim, 4) || threat_dim != NnueNet::kThreatDim) return false;
  }
  const int input_features = kat ? NnueNet::kKatFeatures : halfkp ? NnueNet::kHalfKpFeatures : 0;
  const int serialized_features = kat ? NnueNet::kKatFeatures : halfkp ? NnueNet::kHalfKpFeatures
                                                                         : NnueNet::kFeatures;
  const uint64_t expected_size =
      8 + 4 + 4 + (kat ? 4 : 0) + static_cast<uint64_t>(serialized_features) * NnueNet::kHidden * 2 +
      static_cast<uint64_t>(NnueNet::kHidden) * 2 + static_cast<uint64_t>(kat || halfkp ? 2 : 1) *
          NnueNet::kHidden * 2 + (kat ? NnueNet::kThreatDim * 2 : 0) + 4;
  if (file_size != expected_size) return false;
  NnueNet next{};
  next.kat = kat;
  next.halfkp = halfkp || kat;
  bool ok = true;
  if (kat || halfkp) {
    next.halfkp_w0.resize(input_features);
    for (int f = 0; ok && f < input_features; ++f)
      ok = read_file_exact(in, next.halfkp_w0[f].data(), NnueNet::kHidden * 2);
  } else {
    for (int f = 0; ok && f < NnueNet::kFeatures; ++f)
      ok = read_file_exact(in, next.w0[f].data(), NnueNet::kHidden * 2);
  }
  ok = ok && read_file_exact(in, next.b0.data(), NnueNet::kHidden * 2);
  if (ok) {
    if (kat || halfkp)
      ok = read_file_exact(in, next.halfkp_w1.data(), 2 * NnueNet::kHidden * 2);
    else
      ok = read_file_exact(in, next.w1.data(), NnueNet::kHidden * 2);
  }
  if (ok && kat) ok = read_file_exact(in, next.w_threat.data(), NnueNet::kThreatDim * 2);
  ok = ok && read_file_exact(in, &next.b1, 4);
  if (!ok) return false;
  next.loaded = true;
  net_ = std::move(next);
  set_enabled(enabled_);
  return true;
#endif
}

#if !defined(NSCE_PER2_ONLY)
void Nnue::add_piece_for(NnueAccumulator& acc, Color perspective, Piece pc, Square sq) const {
  if (pc == NO_PIECE) return;
  const int feature = net_.kat ? kat_feature(perspective, acc.king_bucket[perspective],
                                             acc.mirror[perspective], pc, sq)
                               : halfkp_feature(perspective, acc.king_bucket[perspective], pc, sq);
  const auto& column = net_.halfkp_w0[feature];
#if defined(NSCE_SIMD_KERNELS)
  acc_add_avx(acc.half[perspective].data(), column.data());
#else
  for (int h = 0; h < NnueNet::kHidden; ++h)
    acc.half[perspective][h] = clamp_i16(acc.half[perspective][h] + column[h]);
#endif
}

void Nnue::remove_piece_for(NnueAccumulator& acc, Color perspective, Piece pc, Square sq) const {
  if (pc == NO_PIECE) return;
  const int feature = net_.kat ? kat_feature(perspective, acc.king_bucket[perspective],
                                             acc.mirror[perspective], pc, sq)
                               : halfkp_feature(perspective, acc.king_bucket[perspective], pc, sq);
  const auto& column = net_.halfkp_w0[feature];
#if defined(NSCE_SIMD_KERNELS)
  acc_sub_avx(acc.half[perspective].data(), column.data());
#else
  for (int h = 0; h < NnueNet::kHidden; ++h)
    acc.half[perspective][h] = clamp_i16(acc.half[perspective][h] - column[h]);
#endif
}

void Nnue::refresh_perspective(const Position& pos, NnueAccumulator& acc, Color perspective) const {
  int mirror = 0;
  acc.king_bucket[perspective] = static_cast<uint8_t>(
      net_.kat ? kat_king_bucket(perspective, pos.king_square(perspective), mirror)
               : halfkp_king_bucket(perspective, pos.king_square(perspective)));
  acc.mirror[perspective] = static_cast<uint8_t>(mirror);
  acc.half[perspective] = net_.b0;
  Bitboard occ = pos.occupied();
  while (occ) {
    const Square sq = pop_lsb(occ);
    add_piece_for(acc, perspective, pos.piece_on(sq), sq);
  }
}
#endif

void Nnue::add_piece(NnueAccumulator& acc, Piece pc, Square sq) const {
  if (pc == NO_PIECE) return;
  if (net_.per2) {
    per2_add(acc, pc, sq);
    return;
  }
#if !defined(NSCE_PER2_ONLY)
  if (net_.per1) {
    ++acc.piece_count;
    const int ft = net_.per1_ft;
    const int16_t* col_w = net_.per1_w0.data() + per1_feature(WHITE, pc, sq) * ft;
    const int16_t* col_b = net_.per1_w0.data() + per1_feature(BLACK, pc, sq) * ft;
#if defined(NSCE_SIMD_KERNELS)
    per1_acc_add2(acc.per1[WHITE].data(), acc.per1[BLACK].data(), col_w, col_b, ft);
#else
    for (int h = 0; h < ft; ++h) {
      acc.per1[WHITE][h] = clamp_i16(acc.per1[WHITE][h] + col_w[h]);
      acc.per1[BLACK][h] = clamp_i16(acc.per1[BLACK][h] + col_b[h]);
    }
#endif
    return;
  }
  if (net_.halfkp) {
    add_piece_for(acc, WHITE, pc, sq);
    add_piece_for(acc, BLACK, pc, sq);
    return;
  }
  // One-sided 768: the output weights are all positive behind a ReLU, so one
  // pass can only say "white is ahead". Keep a second accumulator for the
  // colour-flipped board; evaluate() subtracts the two passes.
  const auto& col = net_.w0[nnue_feature(pc, sq)];
  const auto& flipped = net_.w0[per1_feature(BLACK, pc, sq)];
#if defined(NSCE_SIMD_KERNELS)
  acc_add_avx(acc.v.data(), col.data());
  acc_add_avx(acc.half[BLACK].data(), flipped.data());
#else
  for (int h = 0; h < NnueNet::kHidden; ++h) {
    acc.v[h] = clamp_i16(acc.v[h] + col[h]);
    acc.half[BLACK][h] = clamp_i16(acc.half[BLACK][h] + flipped[h]);
  }
#endif
#endif
}

void Nnue::remove_piece(NnueAccumulator& acc, Piece pc, Square sq) const {
  if (pc == NO_PIECE) return;
  if (net_.per2) {
    per2_remove(acc, pc, sq);
    return;
  }
#if !defined(NSCE_PER2_ONLY)
  if (net_.per1) {
    if (acc.piece_count) --acc.piece_count;
    const int ft = net_.per1_ft;
    const int16_t* col_w = net_.per1_w0.data() + per1_feature(WHITE, pc, sq) * ft;
    const int16_t* col_b = net_.per1_w0.data() + per1_feature(BLACK, pc, sq) * ft;
#if defined(NSCE_SIMD_KERNELS)
    per1_acc_sub2(acc.per1[WHITE].data(), acc.per1[BLACK].data(), col_w, col_b, ft);
#else
    for (int h = 0; h < ft; ++h) {
      acc.per1[WHITE][h] = clamp_i16(acc.per1[WHITE][h] - col_w[h]);
      acc.per1[BLACK][h] = clamp_i16(acc.per1[BLACK][h] - col_b[h]);
    }
#endif
    return;
  }
  if (net_.halfkp) {
    remove_piece_for(acc, WHITE, pc, sq);
    remove_piece_for(acc, BLACK, pc, sq);
    return;
  }
  const auto& col = net_.w0[nnue_feature(pc, sq)];
  const auto& flipped = net_.w0[per1_feature(BLACK, pc, sq)];
#if defined(NSCE_SIMD_KERNELS)
  acc_sub_avx(acc.v.data(), col.data());
  acc_sub_avx(acc.half[BLACK].data(), flipped.data());
#else
  for (int h = 0; h < NnueNet::kHidden; ++h) {
    acc.v[h] = clamp_i16(acc.v[h] - col[h]);
    acc.half[BLACK][h] = clamp_i16(acc.half[BLACK][h] - flipped[h]);
  }
#endif
#endif
}

void Nnue::update_king_move(NnueAccumulator& acc, const Position& pos, Piece king, Square from,
                            Square to) const {
  if (net_.per2) {
    per2_king_move(acc, pos, king, from, to);
    return;
  }
#if !defined(NSCE_PER2_ONLY)
  const Color us = color_of(king);
  const Color them = ~us;
  int mirror = 0;
  const int bucket =
      net_.kat ? kat_king_bucket(us, to, mirror) : halfkp_king_bucket(us, to);
  remove_piece_for(acc, them, king, from);
  add_piece_for(acc, them, king, to);
  if (bucket == acc.king_bucket[us] && static_cast<uint8_t>(mirror) == acc.mirror[us]) {
    remove_piece_for(acc, us, king, from);
    add_piece_for(acc, us, king, to);
    return;
  }
  refresh_perspective(pos, acc, us);
#endif
}

void Nnue::refresh(const Position& pos, NnueAccumulator& acc) const {
  acc.threats_valid = false;
  if (net_.per2) {
    per2_refresh(pos, acc);
    return;
  }
#if !defined(NSCE_PER2_ONLY)
  if (net_.per1) {
    acc.piece_count = 0;
    acc.per1[WHITE] = net_.per1_b0;
    acc.per1[BLACK] = net_.per1_b0;
    Bitboard occ = pos.occupied();
    while (occ) {
      const Square sq = pop_lsb(occ);
      add_piece(acc, pos.piece_on(sq), sq);
    }
    return;
  }
  if (net_.halfkp) {
    for (int perspective = WHITE; perspective <= BLACK; ++perspective) {
      int mirror = 0;
      acc.king_bucket[perspective] = static_cast<uint8_t>(
          net_.kat ? kat_king_bucket(static_cast<Color>(perspective),
                                     pos.king_square(static_cast<Color>(perspective)), mirror)
                   : halfkp_king_bucket(static_cast<Color>(perspective),
                                        pos.king_square(static_cast<Color>(perspective))));
      acc.mirror[perspective] = static_cast<uint8_t>(mirror);
      acc.half[perspective] = net_.b0;
    }
    Bitboard occ = pos.occupied();
    while (occ) {
      const Square sq = pop_lsb(occ);
      add_piece(acc, pos.piece_on(sq), sq);
    }
    return;
  }
  acc.v = net_.b0;
  acc.half[BLACK] = net_.b0;
  Bitboard occ = pos.occupied();
  while (occ) {
    const Square sq = pop_lsb(occ);
    add_piece(acc, pos.piece_on(sq), sq);
  }
#endif
}

int Nnue::evaluate(const NnueAccumulator& acc, Color stm) const {
  if (net_.per2) return per2_evaluate(acc, stm);
#if defined(NSCE_PER2_ONLY)
  return 0;
#else
  if (net_.per1 && net_.per1_simple) {
    const int qa = net_.per1_qa;
    const int qb = net_.per1_qb;
    const int ft = net_.per1_ft;
    const int bucket = net_.per1_out_buckets > 1 ? per1_output_bucket(acc.piece_count) : 0;
    const int16_t* w1 = net_.per1_simple_w1.data() + static_cast<std::size_t>(bucket) * (2 * ft);
    int64_t sum = 0;
#if defined(NSCE_SIMD_KERNELS)
    if (net_.per1_fast) {
      sum = per1_screlu_dot(acc.per1[stm].data(), w1, ft, qa) +
            per1_screlu_dot(acc.per1[~stm].data(), w1 + ft, ft, qa);
    } else
#endif
    {
      auto dot = [&](const int16_t* a, const int16_t* w) {
        for (int i = 0; i < ft; ++i) {
          const int64_t x = std::clamp(static_cast<int>(a[i]), 0, qa);
          sum += x * x * w[i];
        }
      };
      dot(acc.per1[stm].data(), w1);
      dot(acc.per1[~stm].data(), w1 + ft);
    }
    sum /= qa;
    sum += net_.per1_simple_b1[bucket];
    return static_cast<int>(sum * net_.per1_scale / (static_cast<int64_t>(qa) * qb));
  }
  if (net_.per1 && net_.per1_hl) {
    const int qa = net_.per1_qa;
    const int qb = net_.per1_qb;
    const int ft = net_.per1_ft;
    // Clamped activations, side to move first. Squared inside the dot.
    alignas(32) std::array<int16_t, 2 * NnueNet::kPer1Acc> act;
#if defined(NSCE_SIMD_KERNELS)
    per1_clamp(acc.per1[stm].data(), act.data(), ft, qa);
    per1_clamp(acc.per1[~stm].data(), act.data() + ft, ft, qa);
#else
    for (int i = 0; i < ft; ++i) {
      act[i] = static_cast<int16_t>(std::clamp(static_cast<int>(acc.per1[stm][i]), 0, qa));
      act[ft + i] = static_cast<int16_t>(std::clamp(static_cast<int>(acc.per1[~stm][i]), 0, qa));
    }
#endif
    std::array<int32_t, NnueNet::kPer1Hl> h{};
    for (int j = 0; j < NnueNet::kPer1Hl; ++j) {
      const int16_t* w = net_.per1_hl_w1.data() + static_cast<std::size_t>(j) * (2 * ft);
      int64_t s = 0;
#if defined(NSCE_SIMD_KERNELS)
      if (net_.per1_fast) {
        s = per1_sq_dot(act.data(), w, ft) + per1_sq_dot(act.data() + ft, w + ft, ft);
      } else
#endif
      {
        for (int i = 0; i < 2 * ft; ++i) s += static_cast<int64_t>(act[i]) * act[i] * w[i];
      }
      s = s / qa + net_.per1_hl_b1[j];
      const int x = std::clamp(static_cast<int>(s / qb), 0, qa);
      h[j] = x * x;
    }
#if defined(NSCE_SIMD_KERNELS)
    int64_t sum = per1_dot_i16(h.data(), net_.per1_hl_w2.data(), NnueNet::kPer1Hl);
#else
    int64_t sum = 0;
    for (int j = 0; j < NnueNet::kPer1Hl; ++j)
      sum += static_cast<int64_t>(h[j]) * net_.per1_hl_w2[j];
#endif
    sum = sum / qa + net_.per1_hl_b2;
    return static_cast<int>(sum * net_.per1_scale / (static_cast<int64_t>(qa) * qb));
  }
  if (net_.per1) {
    const int bucket = per1_output_bucket(acc.piece_count);
    const int qa = net_.per1_qa;
    const int qb = net_.per1_qb;
    const int half = NnueNet::kPer1Hidden / 2;
    std::array<int32_t, NnueNet::kPer1Hidden> pair{};
    auto fill_pair = [&](const int16_t* a, int off) {
      for (int i = 0; i < half; ++i) {
        const int x0 = std::clamp(static_cast<int>(a[i]), 0, qa);
        const int x1 = std::clamp(static_cast<int>(a[half + i]), 0, qa);
        pair[off + i] = x0 * x1 / qa;
      }
    };
    fill_pair(acc.per1[stm].data(), 0);
    fill_pair(acc.per1[~stm].data(), half);

    std::array<int64_t, NnueNet::kPer1L2> h2pre{};
    for (int j = 0; j < NnueNet::kPer1L2; ++j) {
#if defined(NSCE_SIMD_KERNELS)
      int64_t s = per1_dot_i16(pair.data(), net_.per1_l1w[bucket][j].data(), NnueNet::kPer1Hidden);
#else
      int64_t s = 0;
      for (int i = 0; i < NnueNet::kPer1Hidden; ++i)
        s += static_cast<int64_t>(pair[i]) * net_.per1_l1w[bucket][j][i];
#endif
      // pair is already QA (x0*x1/QA). Weights are QB and biases QA*QB, so
      // dot and bias share that scale. Divide by QB only after adding the bias.
      // Dividing the dot by QA first shrinks the trained weights by QA.
      s += net_.per1_l1b[bucket][j];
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
#if defined(NSCE_SIMD_KERNELS)
      int64_t s = per1_dot_i16(h2.data(), net_.per1_l2w[bucket][j].data(), NnueNet::kPer1L2Act);
#else
      int64_t s = 0;
      for (int i = 0; i < NnueNet::kPer1L2Act; ++i)
        s += static_cast<int64_t>(h2[i]) * net_.per1_l2w[bucket][j][i];
#endif
      s += net_.per1_l2b[bucket][j];
      h3pre[j] = s;
    }

    std::array<int32_t, NnueNet::kPer1L3Act> h3{};
    for (int j = 0; j < NnueNet::kPer1L3; ++j) {
      const int x = std::clamp(static_cast<int>(h3pre[j] / qb), 0, qa);
      h3[j] = x;
      h3[NnueNet::kPer1L3 + j] = x * x / qa;
    }

#if defined(NSCE_SIMD_KERNELS)
    int64_t sum = per1_dot_i16(h3.data(), net_.per1_l3w[bucket].data(), NnueNet::kPer1L3Act);
#else
    int64_t sum = 0;
    for (int i = 0; i < NnueNet::kPer1L3Act; ++i)
      sum += static_cast<int64_t>(h3[i]) * net_.per1_l3w[bucket][i];
#endif
    // Output dot, L3 bias, and the L2 CReLU skip are all QA*QB.
    sum += net_.per1_l3b[bucket];
    sum += skip;
    return static_cast<int>(sum * net_.per1_scale / (static_cast<int64_t>(qa) * qb));
  }
  if (net_.halfkp) {
    int32_t sum = net_.b1;
#if defined(NSCE_SIMD_KERNELS)
    sum = affine_dual_avx(acc.half[stm].data(), acc.half[~stm].data(), net_.halfkp_w1.data(), net_.b1);
#else
    for (int side = 0; side < 2; ++side) {
      Color perspective = side == 0 ? stm : ~stm;
      const int16_t* weights = net_.halfkp_w1.data() + side * NnueNet::kHidden;
      for (int h = 0; h < NnueNet::kHidden; ++h) {
        int16_t x = acc.half[perspective][h];
        x = std::clamp<int16_t>(x, 0, 127 * NnueNet::kWeightScale);
        sum += static_cast<int32_t>(x) * weights[h];
      }
    }
#endif
    return static_cast<int>(sum / (NnueNet::kWeightScale * NnueNet::kWeightScale));
  }
  // White's pass minus the same net on the colour-flipped board. The output
  // bias cancels, and swapping colours negates the score exactly.
#if defined(NSCE_SIMD_KERNELS)
  const int32_t sum = affine_avx(acc.v.data(), net_.w1.data(), 0) -
                      affine_avx(acc.half[BLACK].data(), net_.w1.data(), 0);
#else
  const int kMax = 127 * NnueNet::kWeightScale;
  int32_t sum = 0;
  for (int h = 0; h < NnueNet::kHidden; ++h) {
    const int white = std::clamp(static_cast<int>(acc.v[h]), 0, kMax);
    const int black = std::clamp(static_cast<int>(acc.half[BLACK][h]), 0, kMax);
    sum += (white - black) * net_.w1[h];
  }
#endif
  const int score = static_cast<int>(sum / (NnueNet::kWeightScale * NnueNet::kWeightScale));
  return (stm == WHITE) ? score : -score;
#endif
}

int Nnue::evaluate(const Position& pos) const {
  int score = evaluate(pos.nnue_acc(), pos.side_to_move());
#if defined(NSCE_PER2_ONLY)
  return score;
#else
  if (!net_.kat) return score;
  const Color stm = pos.side_to_move();
  auto& acc = const_cast<NnueAccumulator&>(pos.nnue_acc());
  if (!acc.threats_valid || acc.threats_stm != static_cast<uint8_t>(stm)) {
    int threat_values[NnueNet::kThreatDim]{};
    kat_threats(pos, stm, threat_values);
    for (int i = 0; i < NnueNet::kThreatDim; ++i) acc.threats[i] = static_cast<int16_t>(threat_values[i]);
    acc.threats_stm = static_cast<uint8_t>(stm);
    acc.threats_valid = true;
  }
  const int16_t* w = net_.w_threat.data();
  int32_t extra = 0;
  for (int pt = 0; pt < 6; ++pt) {
    extra += acc.threats[pt] * w[pt];
    extra += acc.threats[6 + pt] * w[6 + pt];
  }
  return score + static_cast<int>(extra / NnueNet::kWeightScale);
#endif
}

}  // namespace nsce

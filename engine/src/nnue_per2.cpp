// NSCEPER2: king-bucketed, horizontally mirrored dual-perspective nets.
//
// File layout (little-endian), written by tools/pack_nsceper2.py:
//   magic[8] = NSCEPER2
//   i32 version=1 arch ft in_buckets out_buckets l2 l3 qa qb scale pair_shift
//   u8  layout[32]                     bullet ChessBucketsMirrored layout
//   i16 w0[in_buckets * 768][ft]       feature transformer, QA
//   i16 b0[ft]                         QA
//   arch 0 (simple, v2):
//     i16 w1[out_buckets][2 * ft]      QB, stm half first
//     i32 b1[out_buckets]              QA * QB
//   arch 1 (layered, v3), l2 = 16, l3 = 32:
//     i8  l1w[out_buckets][l2][ft]     QB, input = pairwise CReLU (stm half, ntm half)
//     f32 l1b[out_buckets][l2]
//     f32 l2w[out_buckets][l3][l2]
//     f32 l2b[out_buckets][l3]
//     f32 l3w[out_buckets][l3]
//     f32 l3b[out_buckets]
//
// The feature transformer and its updates are integer and exact. In the
// layered head, the pairwise product is (a * b) >> pair_shift, rounded to
// nearest, with a and b clamped to [0, qa], so qa = 255 and shift 9 give u8
// inputs in [0, 127];
// the first layer is a sparse int8 dot product over the non-zero inputs, and
// everything after it is float32 in a fixed order (this file is compiled
// with -ffp-contract=off), so tools/per2_ref.py can reproduce it bit for bit.

#include "nsce/board.hpp"
#include "nsce/nnue.hpp"

#include <algorithm>
#include <cstring>
#include <cstdio>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace nsce {
namespace {

constexpr int kL2 = NnueNet::kPer2L2;
constexpr int kL3 = NnueNet::kPer2L3;
static_assert(kL2 == 16, "the sparse kernel writes 16 outputs");

// ---------------------------------------------------------------------------
// Accumulator kernels. n is a multiple of 64. Wrapping int16 arithmetic is
// associative, so any order of adds and subtracts (incremental, cached
// refresh, full refresh) lands on the same accumulator.

#if defined(__AVX2__)
// add_col and sub_col also run on refresh-cache entries, which live in a
// std::vector, so they do not assume 32-byte alignment.
inline void add_col(int16_t* acc, const int16_t* col, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, c));
  }
}
inline void sub_col(int16_t* acc, const int16_t* col, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, c));
  }
}
inline void add2(int16_t* aw, int16_t* ab, const int16_t* cw, const int16_t* cb, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw + i));
    const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab + i));
    _mm256_store_si256(reinterpret_cast<__m256i*>(aw + i),
                       _mm256_add_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cw + i))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ab + i),
                       _mm256_add_epi16(b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb + i))));
  }
}
inline void sub2(int16_t* aw, int16_t* ab, const int16_t* cw, const int16_t* cb, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw + i));
    const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab + i));
    _mm256_store_si256(reinterpret_cast<__m256i*>(aw + i),
                       _mm256_sub_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cw + i))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ab + i),
                       _mm256_sub_epi16(b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb + i))));
  }
}
inline void sub1_add1(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* a0, int n) {
  for (int i = 0; i < n; i += 16) {
    __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + i)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
}
inline void sub2_add1(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* s1, const int16_t* a0,
                      int n) {
  for (int i = 0; i < n; i += 16) {
    __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + i)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
}
inline void sub2_add2(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* s1, const int16_t* a0,
                      const int16_t* a1, int n) {
  for (int i = 0; i < n; i += 16) {
    __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + i)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
}
inline __m256i load_i8_as_i16(const int8_t* p) {
  return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
inline void add_col_i8(int16_t* acc, const int8_t* col, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, load_i8_as_i16(col + i)));
  }
}
inline void sub_col_i8(int16_t* acc, const int8_t* col, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, load_i8_as_i16(col + i)));
  }
}
inline void add2_i8(int16_t* aw, int16_t* ab, const int8_t* cw, const int8_t* cb, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw + i));
    const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab + i));
    _mm256_store_si256(reinterpret_cast<__m256i*>(aw + i), _mm256_add_epi16(w, load_i8_as_i16(cw + i)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ab + i), _mm256_add_epi16(b, load_i8_as_i16(cb + i)));
  }
}
inline void sub2_i8(int16_t* aw, int16_t* ab, const int8_t* cw, const int8_t* cb, int n) {
  for (int i = 0; i < n; i += 16) {
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw + i));
    const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab + i));
    _mm256_store_si256(reinterpret_cast<__m256i*>(aw + i), _mm256_sub_epi16(w, load_i8_as_i16(cw + i)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ab + i), _mm256_sub_epi16(b, load_i8_as_i16(cb + i)));
  }
}
inline void sub1_add1_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* a0, int n) {
  for (int i = 0; i < n; i += 64) {
    __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
    __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
    v0 = _mm256_add_epi16(_mm256_sub_epi16(v0, load_i8_as_i16(s0 + i)), load_i8_as_i16(a0 + i));
    v1 = _mm256_add_epi16(_mm256_sub_epi16(v1, load_i8_as_i16(s0 + i + 16)), load_i8_as_i16(a0 + i + 16));
    v2 = _mm256_add_epi16(_mm256_sub_epi16(v2, load_i8_as_i16(s0 + i + 32)), load_i8_as_i16(a0 + i + 32));
    v3 = _mm256_add_epi16(_mm256_sub_epi16(v3, load_i8_as_i16(s0 + i + 48)), load_i8_as_i16(a0 + i + 48));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
  }
}
inline void sub2_add1_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* s1, const int8_t* a0,
                         int n) {
  for (int i = 0; i < n; i += 64) {
    __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
    __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
    v0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(v0, load_i8_as_i16(s0 + i)), load_i8_as_i16(s1 + i)),
                          load_i8_as_i16(a0 + i));
    v1 = _mm256_add_epi16(
        _mm256_sub_epi16(_mm256_sub_epi16(v1, load_i8_as_i16(s0 + i + 16)), load_i8_as_i16(s1 + i + 16)),
        load_i8_as_i16(a0 + i + 16));
    v2 = _mm256_add_epi16(
        _mm256_sub_epi16(_mm256_sub_epi16(v2, load_i8_as_i16(s0 + i + 32)), load_i8_as_i16(s1 + i + 32)),
        load_i8_as_i16(a0 + i + 32));
    v3 = _mm256_add_epi16(
        _mm256_sub_epi16(_mm256_sub_epi16(v3, load_i8_as_i16(s0 + i + 48)), load_i8_as_i16(s1 + i + 48)),
        load_i8_as_i16(a0 + i + 48));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
  }
}
inline void sub2_add2_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* s1, const int8_t* a0,
                         const int8_t* a1, int n) {
  for (int i = 0; i < n; i += 64) {
    __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
    __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
    v0 = _mm256_add_epi16(
        _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(v0, load_i8_as_i16(s0 + i)), load_i8_as_i16(s1 + i)),
                         load_i8_as_i16(a0 + i)),
        load_i8_as_i16(a1 + i));
    v1 = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(v1, load_i8_as_i16(s0 + i + 16)), load_i8_as_i16(s1 + i + 16)),
            load_i8_as_i16(a0 + i + 16)),
        load_i8_as_i16(a1 + i + 16));
    v2 = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(v2, load_i8_as_i16(s0 + i + 32)), load_i8_as_i16(s1 + i + 32)),
            load_i8_as_i16(a0 + i + 32)),
        load_i8_as_i16(a1 + i + 32));
    v3 = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(v3, load_i8_as_i16(s0 + i + 48)), load_i8_as_i16(s1 + i + 48)),
            load_i8_as_i16(a0 + i + 48)),
        load_i8_as_i16(a1 + i + 48));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
  }
}
inline void sub_add_many_i8(int16_t* dst, const int16_t* src, const int8_t* const* subs, int n_sub,
                            const int8_t* const* adds, int n_add, int n) {
  for (int i = 0; i < n; i += 64) {
    __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
    __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
    for (int k = 0; k < n_sub; ++k) {
      const int8_t* s = subs[k];
      v0 = _mm256_sub_epi16(v0, load_i8_as_i16(s + i));
      v1 = _mm256_sub_epi16(v1, load_i8_as_i16(s + i + 16));
      v2 = _mm256_sub_epi16(v2, load_i8_as_i16(s + i + 32));
      v3 = _mm256_sub_epi16(v3, load_i8_as_i16(s + i + 48));
    }
    for (int k = 0; k < n_add; ++k) {
      const int8_t* a = adds[k];
      v0 = _mm256_add_epi16(v0, load_i8_as_i16(a + i));
      v1 = _mm256_add_epi16(v1, load_i8_as_i16(a + i + 16));
      v2 = _mm256_add_epi16(v2, load_i8_as_i16(a + i + 32));
      v3 = _mm256_add_epi16(v3, load_i8_as_i16(a + i + 48));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
  }
}
#elif defined(__wasm_simd128__)
inline void add_col(int16_t* acc, const int16_t* col, int n) {
  for (int i = 0; i < n; i += 8)
    wasm_v128_store(acc + i, wasm_i16x8_add(wasm_v128_load(acc + i), wasm_v128_load(col + i)));
}
inline void sub_col(int16_t* acc, const int16_t* col, int n) {
  for (int i = 0; i < n; i += 8)
    wasm_v128_store(acc + i, wasm_i16x8_sub(wasm_v128_load(acc + i), wasm_v128_load(col + i)));
}
inline void add2(int16_t* aw, int16_t* ab, const int16_t* cw, const int16_t* cb, int n) {
  for (int i = 0; i < n; i += 8) {
    wasm_v128_store(aw + i, wasm_i16x8_add(wasm_v128_load(aw + i), wasm_v128_load(cw + i)));
    wasm_v128_store(ab + i, wasm_i16x8_add(wasm_v128_load(ab + i), wasm_v128_load(cb + i)));
  }
}
inline void sub2(int16_t* aw, int16_t* ab, const int16_t* cw, const int16_t* cb, int n) {
  for (int i = 0; i < n; i += 8) {
    wasm_v128_store(aw + i, wasm_i16x8_sub(wasm_v128_load(aw + i), wasm_v128_load(cw + i)));
    wasm_v128_store(ab + i, wasm_i16x8_sub(wasm_v128_load(ab + i), wasm_v128_load(cb + i)));
  }
}
inline void sub1_add1(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* a0, int n) {
  for (int i = 0; i < n; i += 8) {
    v128_t v = wasm_v128_load(src + i);
    v = wasm_i16x8_sub(v, wasm_v128_load(s0 + i));
    v = wasm_i16x8_add(v, wasm_v128_load(a0 + i));
    wasm_v128_store(dst + i, v);
  }
}
inline void sub2_add1(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* s1, const int16_t* a0,
                      int n) {
  for (int i = 0; i < n; i += 8) {
    v128_t v = wasm_v128_load(src + i);
    v = wasm_i16x8_sub(v, wasm_v128_load(s0 + i));
    v = wasm_i16x8_sub(v, wasm_v128_load(s1 + i));
    v = wasm_i16x8_add(v, wasm_v128_load(a0 + i));
    wasm_v128_store(dst + i, v);
  }
}
inline void sub2_add2(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* s1, const int16_t* a0,
                      const int16_t* a1, int n) {
  for (int i = 0; i < n; i += 8) {
    v128_t v = wasm_v128_load(src + i);
    v = wasm_i16x8_sub(v, wasm_v128_load(s0 + i));
    v = wasm_i16x8_sub(v, wasm_v128_load(s1 + i));
    v = wasm_i16x8_add(v, wasm_v128_load(a0 + i));
    v = wasm_i16x8_add(v, wasm_v128_load(a1 + i));
    wasm_v128_store(dst + i, v);
  }
}
inline void add_col_i8(int16_t* acc, const int8_t* col, int n) {
  for (int i = 0; i < n; i += 16) {
    const v128_t raw = wasm_v128_load(col + i);
    wasm_v128_store(acc + i, wasm_i16x8_add(wasm_v128_load(acc + i), wasm_i16x8_extend_low_i8x16(raw)));
    wasm_v128_store(acc + i + 8, wasm_i16x8_add(wasm_v128_load(acc + i + 8), wasm_i16x8_extend_high_i8x16(raw)));
  }
}
inline void sub_col_i8(int16_t* acc, const int8_t* col, int n) {
  for (int i = 0; i < n; i += 16) {
    const v128_t raw = wasm_v128_load(col + i);
    wasm_v128_store(acc + i, wasm_i16x8_sub(wasm_v128_load(acc + i), wasm_i16x8_extend_low_i8x16(raw)));
    wasm_v128_store(acc + i + 8, wasm_i16x8_sub(wasm_v128_load(acc + i + 8), wasm_i16x8_extend_high_i8x16(raw)));
  }
}
inline void add2_i8(int16_t* aw, int16_t* ab, const int8_t* cw, const int8_t* cb, int n) {
  add_col_i8(aw, cw, n);
  add_col_i8(ab, cb, n);
}
inline void sub2_i8(int16_t* aw, int16_t* ab, const int8_t* cw, const int8_t* cb, int n) {
  sub_col_i8(aw, cw, n);
  sub_col_i8(ab, cb, n);
}
inline void sub1_add1_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* a0, int n) {
  for (int i = 0; i < n; i += 16) {
    const v128_t rs0 = wasm_v128_load(s0 + i);
    const v128_t ra0 = wasm_v128_load(a0 + i);
    v128_t lo = wasm_i16x8_sub(wasm_v128_load(src + i), wasm_i16x8_extend_low_i8x16(rs0));
    v128_t hi = wasm_i16x8_sub(wasm_v128_load(src + i + 8), wasm_i16x8_extend_high_i8x16(rs0));
    lo = wasm_i16x8_add(lo, wasm_i16x8_extend_low_i8x16(ra0));
    hi = wasm_i16x8_add(hi, wasm_i16x8_extend_high_i8x16(ra0));
    wasm_v128_store(dst + i, lo);
    wasm_v128_store(dst + i + 8, hi);
  }
}
inline void sub2_add1_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* s1, const int8_t* a0,
                         int n) {
  for (int i = 0; i < n; i += 16) {
    const v128_t rs0 = wasm_v128_load(s0 + i);
    const v128_t rs1 = wasm_v128_load(s1 + i);
    const v128_t ra0 = wasm_v128_load(a0 + i);
    v128_t lo = wasm_i16x8_sub(wasm_v128_load(src + i), wasm_i16x8_extend_low_i8x16(rs0));
    v128_t hi = wasm_i16x8_sub(wasm_v128_load(src + i + 8), wasm_i16x8_extend_high_i8x16(rs0));
    lo = wasm_i16x8_sub(lo, wasm_i16x8_extend_low_i8x16(rs1));
    hi = wasm_i16x8_sub(hi, wasm_i16x8_extend_high_i8x16(rs1));
    lo = wasm_i16x8_add(lo, wasm_i16x8_extend_low_i8x16(ra0));
    hi = wasm_i16x8_add(hi, wasm_i16x8_extend_high_i8x16(ra0));
    wasm_v128_store(dst + i, lo);
    wasm_v128_store(dst + i + 8, hi);
  }
}
inline void sub2_add2_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* s1, const int8_t* a0,
                         const int8_t* a1, int n) {
  for (int i = 0; i < n; i += 16) {
    const v128_t rs0 = wasm_v128_load(s0 + i);
    const v128_t rs1 = wasm_v128_load(s1 + i);
    const v128_t ra0 = wasm_v128_load(a0 + i);
    const v128_t ra1 = wasm_v128_load(a1 + i);
    v128_t lo = wasm_i16x8_sub(wasm_v128_load(src + i), wasm_i16x8_extend_low_i8x16(rs0));
    v128_t hi = wasm_i16x8_sub(wasm_v128_load(src + i + 8), wasm_i16x8_extend_high_i8x16(rs0));
    lo = wasm_i16x8_sub(lo, wasm_i16x8_extend_low_i8x16(rs1));
    hi = wasm_i16x8_sub(hi, wasm_i16x8_extend_high_i8x16(rs1));
    lo = wasm_i16x8_add(lo, wasm_i16x8_extend_low_i8x16(ra0));
    hi = wasm_i16x8_add(hi, wasm_i16x8_extend_high_i8x16(ra0));
    lo = wasm_i16x8_add(lo, wasm_i16x8_extend_low_i8x16(ra1));
    hi = wasm_i16x8_add(hi, wasm_i16x8_extend_high_i8x16(ra1));
    wasm_v128_store(dst + i, lo);
    wasm_v128_store(dst + i + 8, hi);
  }
}
inline void sub_add_many_i8(int16_t* dst, const int16_t* src, const int8_t* const* subs, int n_sub,
                            const int8_t* const* adds, int n_add, int n) {
  for (int i = 0; i < n; i += 16) {
    v128_t lo = wasm_v128_load(src + i);
    v128_t hi = wasm_v128_load(src + i + 8);
    for (int k = 0; k < n_sub; ++k) {
      const v128_t rs = wasm_v128_load(subs[k] + i);
      lo = wasm_i16x8_sub(lo, wasm_i16x8_extend_low_i8x16(rs));
      hi = wasm_i16x8_sub(hi, wasm_i16x8_extend_high_i8x16(rs));
    }
    for (int k = 0; k < n_add; ++k) {
      const v128_t ra = wasm_v128_load(adds[k] + i);
      lo = wasm_i16x8_add(lo, wasm_i16x8_extend_low_i8x16(ra));
      hi = wasm_i16x8_add(hi, wasm_i16x8_extend_high_i8x16(ra));
    }
    wasm_v128_store(dst + i, lo);
    wasm_v128_store(dst + i + 8, hi);
  }
}
#else
inline int16_t wrap16(int v) { return static_cast<int16_t>(static_cast<uint16_t>(v)); }
inline void add_col(int16_t* acc, const int16_t* col, int n) {
  for (int i = 0; i < n; ++i) acc[i] = wrap16(acc[i] + col[i]);
}
inline void sub_col(int16_t* acc, const int16_t* col, int n) {
  for (int i = 0; i < n; ++i) acc[i] = wrap16(acc[i] - col[i]);
}
inline void add2(int16_t* aw, int16_t* ab, const int16_t* cw, const int16_t* cb, int n) {
  add_col(aw, cw, n);
  add_col(ab, cb, n);
}
inline void sub2(int16_t* aw, int16_t* ab, const int16_t* cw, const int16_t* cb, int n) {
  sub_col(aw, cw, n);
  sub_col(ab, cb, n);
}
inline void sub1_add1(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* a0, int n) {
  for (int i = 0; i < n; ++i) dst[i] = wrap16(src[i] - s0[i] + a0[i]);
}
inline void sub2_add1(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* s1, const int16_t* a0,
                      int n) {
  for (int i = 0; i < n; ++i) dst[i] = wrap16(src[i] - s0[i] - s1[i] + a0[i]);
}
inline void sub2_add2(int16_t* dst, const int16_t* src, const int16_t* s0, const int16_t* s1, const int16_t* a0,
                      const int16_t* a1, int n) {
  for (int i = 0; i < n; ++i) dst[i] = wrap16(src[i] - s0[i] - s1[i] + a0[i] + a1[i]);
}
inline void add_col_i8(int16_t* acc, const int8_t* col, int n) {
  for (int i = 0; i < n; ++i) acc[i] = wrap16(acc[i] + static_cast<int16_t>(col[i]));
}
inline void sub_col_i8(int16_t* acc, const int8_t* col, int n) {
  for (int i = 0; i < n; ++i) acc[i] = wrap16(acc[i] - static_cast<int16_t>(col[i]));
}
inline void add2_i8(int16_t* aw, int16_t* ab, const int8_t* cw, const int8_t* cb, int n) {
  add_col_i8(aw, cw, n);
  add_col_i8(ab, cb, n);
}
inline void sub2_i8(int16_t* aw, int16_t* ab, const int8_t* cw, const int8_t* cb, int n) {
  sub_col_i8(aw, cw, n);
  sub_col_i8(ab, cb, n);
}
inline void sub1_add1_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* a0, int n) {
  for (int i = 0; i < n; ++i) dst[i] = wrap16(src[i] - static_cast<int16_t>(s0[i]) + static_cast<int16_t>(a0[i]));
}
inline void sub2_add1_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* s1, const int8_t* a0,
                         int n) {
  for (int i = 0; i < n; ++i)
    dst[i] = wrap16(src[i] - static_cast<int16_t>(s0[i]) - static_cast<int16_t>(s1[i]) + static_cast<int16_t>(a0[i]));
}
inline void sub2_add2_i8(int16_t* dst, const int16_t* src, const int8_t* s0, const int8_t* s1, const int8_t* a0,
                         const int8_t* a1, int n) {
  for (int i = 0; i < n; ++i)
    dst[i] = wrap16(src[i] - static_cast<int16_t>(s0[i]) - static_cast<int16_t>(s1[i]) + static_cast<int16_t>(a0[i]) +
                    static_cast<int16_t>(a1[i]));
}
inline void sub_add_many_i8(int16_t* dst, const int16_t* src, const int8_t* const* subs, int n_sub,
                            const int8_t* const* adds, int n_add, int n) {
  for (int i = 0; i < n; ++i) {
    int v = src[i];
    for (int k = 0; k < n_sub; ++k) v -= static_cast<int16_t>(subs[k][i]);
    for (int k = 0; k < n_add; ++k) v += static_cast<int16_t>(adds[k][i]);
    dst[i] = wrap16(v);
  }
}
#endif

// Generalized row lists for multi-stream lazy accumulator updates (Phase 2.1).
// Any incremental feature stream (HalfKA, PP_3Wide pawn pairs, pawn structure,
// king shield) simply pushes its removed/added int8_t* row pointers here and
// updates the shared FT accumulator in a single fused memory pass.
struct RowListsI8 {
  static constexpr int kMaxRows = 96;
  const int8_t* sub[kMaxRows];
  const int8_t* add[kMaxRows];
  const int16_t* psqt_sub[kMaxRows];
  const int16_t* psqt_add[kMaxRows];
  int n_sub = 0;
  int n_add = 0;
  int n_psqt_sub = 0;
  int n_psqt_add = 0;

  inline void push_sub(const int8_t* row, const int16_t* psqt_row = nullptr) {
    sub[n_sub++] = row;
    if (psqt_row) psqt_sub[n_psqt_sub++] = psqt_row;
  }
  inline void push_add(const int8_t* row, const int16_t* psqt_row = nullptr) {
    add[n_add++] = row;
    if (psqt_row) psqt_add[n_psqt_add++] = psqt_row;
  }
};

inline void apply_row_lists_i8(int16_t* dst, const int16_t* src, const RowListsI8& rows, int n) {
  if (rows.n_sub == 1 && rows.n_add == 1) {
    sub1_add1_i8(dst, src, rows.sub[0], rows.add[0], n);
  } else if (rows.n_sub == 2 && rows.n_add == 1) {
    sub2_add1_i8(dst, src, rows.sub[0], rows.sub[1], rows.add[0], n);
  } else if (rows.n_sub == 2 && rows.n_add == 2) {
    sub2_add2_i8(dst, src, rows.sub[0], rows.sub[1], rows.add[0], rows.add[1], n);
  } else if (rows.n_sub == 0 && rows.n_add == 0) {
    std::memcpy(dst, src, static_cast<std::size_t>(n) * sizeof(int16_t));
  } else {
    sub_add_many_i8(dst, src, rows.sub, rows.n_sub, rows.add, rows.n_add, n);
  }
}

inline void apply_psqt_lists(int32_t* dst, const int32_t* src, const RowListsI8& rows, int ob) {
  for (int k = 0; k < ob; ++k) {
    int32_t v = src[k];
    for (int j = 0; j < rows.n_psqt_sub; ++j) v -= rows.psqt_sub[j][k];
    for (int j = 0; j < rows.n_psqt_add; ++j) v += rows.psqt_add[j][k];
    dst[k] = v;
  }
}

inline int per2_output_bucket(const NnueAccumulator& acc, int out_buckets) {
  if (out_buckets <= 1) return 0;
  const int mat_b = per1_output_bucket(acc.piece_count);
  if (out_buckets == 8) return mat_b;
  const int pawns_hi = popcount(acc.pawns[WHITE] | acc.pawns[BLACK]) >= 10 ? 1 : 0;
  return mat_b * 4 + static_cast<int>(acc.has_queens) * 2 + pawns_hi;
}

// ---------------------------------------------------------------------------
// PP_3Wide (Phase 2.2): 1,536 incremental pawn-pair features in a 3-file window.
// Canonical perspective+mirrored coordinates (ranks 1..6, files 0..7):
//   own-own     [  0.. 383]: (a - 8) * 8  + fwd_idx(df, dr)   for a < b
//   enemy-enemy [384.. 767]: 384 + (a - 8) * 8 + fwd_idx(df, dr) for a < b
//   own-enemy   [768..1535]: 768 + (own - 8) * 16 + opp_idx(df, dr)
constexpr int8_t kPP3FwdIdx[3][4] = {
    // dr = 0,  1,  2,  3
    {-1, 1, 4, -1},  // df = -1
    {-1, 2, 5, 7},   // df =  0
    {0, 3, 6, -1},   // df = +1
};
constexpr int8_t kPP3OppIdx[3][7] = {
    // dr = -3, -2, -1,  0, +1, +2, +3
    {-1, 1, 4, 7, 9, 12, -1},   // df = -1
    {0, 2, 5, -1, 10, 13, 15},  // df =  0
    {-1, 3, 6, 8, 11, 14, -1},  // df = +1
};

inline int pp3_same_feat(int base_off, int sq1, int sq2) {
  const int a = sq1 < sq2 ? sq1 : sq2;
  const int b = sq1 < sq2 ? sq2 : sq1;
  const int df = (b & 7) - (a & 7);
  const int dr = (b >> 3) - (a >> 3);
  if (df < -1 || df > 1 || dr < 0 || dr > 3) return -1;
  const int idx = kPP3FwdIdx[df + 1][dr];
  return idx >= 0 ? (base_off + (a - 8) * 8 + idx) : -1;
}

inline int pp3_opp_feat(int own_sq, int opp_sq) {
  const int df = (opp_sq & 7) - (own_sq & 7);
  const int dr = (opp_sq >> 3) - (own_sq >> 3);
  if (df < -1 || df > 1 || dr < -3 || dr > 3) return -1;
  const int idx = kPP3OppIdx[df + 1][dr + 3];
  return idx >= 0 ? (768 + (own_sq - 8) * 16 + idx) : -1;
}

inline Bitboard pp3_rel_bb(Bitboard bb, Color p, int mirror) {
  Bitboard out = 0;
  while (bb) {
    const int sq = static_cast<int>(pop_lsb(bb));
    const int rel = (p == WHITE ? sq : (sq ^ 56)) ^ mirror;
    out |= (1ULL << rel);
  }
  return out;
}

// Emits exact removed/added PP_3Wide feature indices between prev_pawns and
// curr_pawns using a 2-step removal/addition pass (guarantees zero double-count
// even when multiple pawns change simultaneously, e.g. captures or Finny refresh).
template <typename OnSub, typename OnAdd>
inline void pp3_emit_diff(Color p, int mirror, const std::array<Bitboard, 2>& prev_pawns,
                          const std::array<Bitboard, 2>& curr_pawns, OnSub&& on_sub, OnAdd&& on_add) {
  const Bitboard p_own = pp3_rel_bb(prev_pawns[p], p, mirror);
  const Bitboard p_opp = pp3_rel_bb(prev_pawns[~p], p, mirror);
  const Bitboard c_own = pp3_rel_bb(curr_pawns[p], p, mirror);
  const Bitboard c_opp = pp3_rel_bb(curr_pawns[~p], p, mirror);

  Bitboard cur_own = p_own;
  Bitboard cur_opp = p_opp;
  Bitboard rem_own = p_own & ~c_own;
  Bitboard rem_opp = p_opp & ~c_opp;
  Bitboard add_own = c_own & ~p_own;
  Bitboard add_opp = c_opp & ~p_opp;

  while (rem_own) {
    const int sq = static_cast<int>(pop_lsb(rem_own));
    cur_own &= ~(1ULL << sq);
    for (Bitboard b = cur_own; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_same_feat(0, sq, o);
      if (f >= 0) on_sub(f);
    }
    for (Bitboard b = cur_opp; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_opp_feat(sq, o);
      if (f >= 0) on_sub(f);
    }
  }
  while (rem_opp) {
    const int sq = static_cast<int>(pop_lsb(rem_opp));
    cur_opp &= ~(1ULL << sq);
    for (Bitboard b = cur_opp; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_same_feat(384, sq, o);
      if (f >= 0) on_sub(f);
    }
    for (Bitboard b = cur_own; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_opp_feat(o, sq);
      if (f >= 0) on_sub(f);
    }
  }
  while (add_own) {
    const int sq = static_cast<int>(pop_lsb(add_own));
    for (Bitboard b = cur_own; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_same_feat(0, sq, o);
      if (f >= 0) on_add(f);
    }
    for (Bitboard b = cur_opp; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_opp_feat(sq, o);
      if (f >= 0) on_add(f);
    }
    cur_own |= (1ULL << sq);
  }
  while (add_opp) {
    const int sq = static_cast<int>(pop_lsb(add_opp));
    for (Bitboard b = cur_opp; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_same_feat(384, sq, o);
      if (f >= 0) on_add(f);
    }
    for (Bitboard b = cur_own; b;) {
      const int o = static_cast<int>(pop_lsb(b));
      const int f = pp3_opp_feat(o, sq);
      if (f >= 0) on_add(f);
    }
    cur_opp |= (1ULL << sq);
  }
}

// ---------------------------------------------------------------------------
// Phase 2.4: Explicit Pawn Structure (384 features, offsets 1536..1919) and
// King Shield / Pawn Storm (72 features, offsets 1920..1991).
constexpr Bitboard kFileA = 0x0101010101010101ULL;

inline Bitboard rel_file_bb(int f) { return kFileA << f; }
inline Bitboard rel_adj_files(int f) {
  return (f > 0 ? (kFileA << (f - 1)) : 0ULL) | (f < 7 ? (kFileA << (f + 1)) : 0ULL);
}
inline Bitboard rel_ranks_above(int r) { return r < 7 ? (~0ULL << (8 * (r + 1))) : 0ULL; }
inline Bitboard rel_ranks_below(int r) { return r > 0 ? ((1ULL << (8 * r)) - 1ULL) : 0ULL; }

inline std::array<Bitboard, 8> pstruct_masks(Bitboard own, Bitboard opp) {
  std::array<Bitboard, 8> m{};
  for (Bitboard b = own; b;) {
    const int sq = static_cast<int>(pop_lsb(b));
    const int f = sq & 7;
    const int r = sq >> 3;
    const Bitboard bit = 1ULL << sq;
    const Bitboard fbb = rel_file_bb(f);
    const Bitboard adj = rel_adj_files(f);
    if ((opp & (fbb | adj) & rel_ranks_above(r)) == 0) m[0] |= bit;  // own passed
    if ((own & adj) == 0) m[1] |= bit;                              // own isolated
    if ((own & fbb & ~bit) != 0) m[2] |= bit;                       // own doubled
    if ((own & adj & ((0xFFULL << (8 * r)) | (0xFFULL << (8 * (r - 1))))) != 0) m[3] |= bit;  // own connected
  }
  for (Bitboard b = opp; b;) {
    const int sq = static_cast<int>(pop_lsb(b));
    const int f = sq & 7;
    const int r = sq >> 3;
    const Bitboard bit = 1ULL << sq;
    const Bitboard fbb = rel_file_bb(f);
    const Bitboard adj = rel_adj_files(f);
    if ((own & (fbb | adj) & rel_ranks_below(r)) == 0) m[4] |= bit;  // opp passed
    if ((opp & adj) == 0) m[5] |= bit;                              // opp isolated
    if ((opp & fbb & ~bit) != 0) m[6] |= bit;                       // opp doubled
    if ((opp & adj & ((0xFFULL << (8 * r)) | (0xFFULL << (8 * (r + 1))))) != 0) m[7] |= bit;  // opp connected
  }
  return m;
}

template <typename OnSub, typename OnAdd>
inline void pstruct_emit_diff(Color p, int mirror, const std::array<Bitboard, 2>& prev_pawns,
                              const std::array<Bitboard, 2>& curr_pawns, OnSub&& on_sub, OnAdd&& on_add) {
  const auto pm = pstruct_masks(pp3_rel_bb(prev_pawns[p], p, mirror), pp3_rel_bb(prev_pawns[~p], p, mirror));
  const auto cm = pstruct_masks(pp3_rel_bb(curr_pawns[p], p, mirror), pp3_rel_bb(curr_pawns[~p], p, mirror));
  for (int k = 0; k < 8; ++k) {
    const int base = NnueNet::kPer2PP3Features + k * 48;
    Bitboard rem = pm[k] & ~cm[k];
    Bitboard add = cm[k] & ~pm[k];
    while (rem) on_sub(base + (static_cast<int>(pop_lsb(rem)) - 8));
    while (add) on_add(base + (static_cast<int>(pop_lsb(add)) - 8));
  }
}

inline std::array<uint64_t, 2> kshield_side_masks(Color side, uint8_t king_sq,
                                                  const std::array<Bitboard, 2>& pawns) {
  std::array<uint64_t, 2> m{0ULL, 0ULL};
  if (king_sq >= 64) return m;
  const int oriented = side == WHITE ? static_cast<int>(king_sq) : (static_cast<int>(king_sq) ^ 56);
  const int flip = (oriented & 7) > 3 ? 7 : 0;
  const int ksq_rel = oriented ^ flip;
  const int kf = ksq_rel & 7;
  const int kr = ksq_rel >> 3;
  if (kr > 2 || kf > 3) return m;
  const Bitboard own = pp3_rel_bb(pawns[side], side, flip);
  const Bitboard opp = pp3_rel_bb(pawns[~side], side, flip);
  for (int df = -1; df <= 1; ++df) {
    const int f = kf + df;
    if (f < 0 || f > 7) continue;
    for (int dr = 1; dr <= 3; ++dr) {
      const int sq = (kr + dr) * 8 + f;
      const int slot = kf * 9 + (df + 1) * 3 + (dr - 1);
      if ((own >> sq) & 1ULL) m[0] |= (1ULL << slot);
      if ((opp >> sq) & 1ULL) m[1] |= (1ULL << slot);
    }
  }
  return m;
}

template <typename OnSub, typename OnAdd>
inline void kshield_emit_diff(Color p, const std::array<uint8_t, 2>& prev_ksq, const std::array<Bitboard, 2>& prev_pawns,
                              const std::array<uint8_t, 2>& curr_ksq, const std::array<Bitboard, 2>& curr_pawns,
                              OnSub&& on_sub, OnAdd&& on_add) {
  const int ks_base = NnueNet::kPer2PP3Features + NnueNet::kPer2PawnStructFeatures;
  const Color sides[2] = {p, ~p};
  for (int s = 0; s < 2; ++s) {
    const Color side = sides[s];
    const auto pm = kshield_side_masks(side, prev_ksq[side], prev_pawns);
    const auto cm = kshield_side_masks(side, curr_ksq[side], curr_pawns);
    for (int k = 0; k < 2; ++k) {
      const int base = ks_base + s * 72 + k * 36;
      uint64_t rem = pm[k] & ~cm[k];
      uint64_t add = cm[k] & ~pm[k];
      while (rem) on_sub(base + static_cast<int>(pop_lsb(rem)));
      while (add) on_add(base + static_cast<int>(pop_lsb(add)));
    }
  }
}

// ---------------------------------------------------------------------------
// Simple head: sum of clamp(x, 0, qa)^2 * w. Same bound as PER1: with
// qa <= 255 and |w| <= 127 a 32-bit lane takes at most 1024 inputs, so the
// SIMD path walks the accumulator in blocks of 1024.

int64_t screlu_dot_scalar(const int16_t* acc, const int16_t* w, int n, int qa) {
  int64_t sum = 0;
  for (int i = 0; i < n; ++i) {
    const int64_t x = std::clamp(static_cast<int>(acc[i]), 0, qa);
    sum += x * x * w[i];
  }
  return sum;
}

#if defined(__AVX2__)
int64_t screlu_dot_block(const int16_t* acc, const int16_t* w, int n, int qa) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vqa = _mm256_set1_epi16(static_cast<int16_t>(qa));
  __m256i sum = zero;
  for (int i = 0; i < n; i += 16) {
    __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
    x = _mm256_min_epi16(_mm256_max_epi16(x, zero), vqa);
    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(x, wv), x));
  }
  const __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum));
  const __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum, 1));
  const __m256i s = _mm256_add_epi64(lo, hi);
  const __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  return _mm_cvtsi128_si64(_mm_add_epi64(t, _mm_unpackhi_epi64(t, t)));
}
#elif defined(__wasm_simd128__)
int64_t screlu_dot_block(const int16_t* acc, const int16_t* w, int n, int qa) {
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vqa = wasm_i16x8_splat(static_cast<int16_t>(qa));
  v128_t sum = wasm_i32x4_splat(0);
  for (int i = 0; i < n; i += 8) {
    const v128_t x = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + i), zero), vqa);
    sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(wasm_i16x8_mul(x, wasm_v128_load(w + i)), x));
  }
  return static_cast<int64_t>(wasm_i32x4_extract_lane(sum, 0)) + wasm_i32x4_extract_lane(sum, 1) +
         static_cast<int64_t>(wasm_i32x4_extract_lane(sum, 2)) + wasm_i32x4_extract_lane(sum, 3);
}
#endif

int64_t screlu_dot(const int16_t* acc, const int16_t* w, int n, int qa, bool fast) {
#if defined(__AVX2__) || defined(__wasm_simd128__)
  if (fast) {
    int64_t sum = 0;
    for (int i = 0; i < n; i += 1024) sum += screlu_dot_block(acc + i, w + i, std::min(1024, n - i), qa);
    return sum;
  }
#else
  (void)fast;
#endif
  return screlu_dot_scalar(acc, w, n, qa);
}

// ---------------------------------------------------------------------------
// Layered head, step 1: pairwise CReLU.
// out[i] = (clamp(a[i]) * clamp(a[i + half]) + 256) >> 9, the product over 512
// rounded to nearest (floor would bias every input down by half a step and
// roughly doubles the error against the float net). The loader only accepts
// qa = 255 with shift 9, so out[i] <= 127.

void pairwise_scalar(const int16_t* acc, uint8_t* out, int half, int qa, int shift) {
  const int round = 1 << (shift - 1);
  for (int i = 0; i < half; ++i) {
    const int a = std::clamp(static_cast<int>(acc[i]), 0, qa);
    const int b = std::clamp(static_cast<int>(acc[half + i]), 0, qa);
    out[i] = static_cast<uint8_t>((a * b + round) >> shift);
  }
}

// 256-entry branchless LUT: kNnzLut[mask] lists the set bit indices of mask
// in ascending order (padded with zeros), so 8 chunks/pairs can be scattered
// into an nnz index buffer in one SIMD add+store with zero branches.
struct NnzLut {
  alignas(16) uint16_t rows[256][8]{};
  constexpr NnzLut() {
    for (int m = 0; m < 256; ++m) {
      int k = 0;
      for (int b = 0; b < 8; ++b)
        if (m & (1 << b)) rows[m][k++] = static_cast<uint16_t>(b);
    }
  }
};
constexpr NnzLut kNnzLut{};

#if defined(__AVX2__)
template <int LeftShift>
void pairwise_avx2(const int16_t* acc, uint8_t* out, int half, int qa) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vqa = _mm256_set1_epi16(static_cast<int16_t>(qa));
  for (int i = 0; i < half; i += 32) {
    const __m256i a0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)), zero), vqa);
    const __m256i a1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero), vqa);
    const __m256i b0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i)), zero), vqa);
    const __m256i b1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i + 16)), zero), vqa);
    const __m256i p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16(a0, LeftShift), b0);
    const __m256i p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16(a1, LeftShift), b1);
    // packus interleaves the 128-bit lanes; the permute puts them back in order.
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), packed);
  }
}
template <int LeftShift>
int pairwise_nnz_avx2(const int16_t* acc, uint8_t* out, uint16_t* nnz, int base_chunk, int half, int qa) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vqa = _mm256_set1_epi16(static_cast<int16_t>(qa));
  int count = 0;
  for (int i = 0; i < half; i += 32) {
    const __m256i a0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)), zero), vqa);
    const __m256i a1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero), vqa);
    const __m256i b0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i)), zero), vqa);
    const __m256i b1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i + 16)), zero), vqa);
    const __m256i p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16(a0, LeftShift), b0);
    const __m256i p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16(a1, LeftShift), b1);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), packed);
    const unsigned mask =
        ~static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero)))) & 0xFFu;
    const __m128i idxs = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(kNnzLut.rows[mask])),
                                       _mm_set1_epi16(static_cast<int16_t>(base_chunk + (i >> 2))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + count), idxs);
    count += __builtin_popcount(mask);
  }
  return count;
}
void pairwise(const int16_t* acc, uint8_t* out, int half, int qa, int shift) {
  if (shift == 7) {
    pairwise_avx2<8>(acc, out, half, qa);
  } else {
    pairwise_avx2<6>(acc, out, half, qa);
  }
}
int pairwise_nnz(const int16_t* acc, uint8_t* out, uint16_t* nnz, int base_chunk, int half, int qa, int shift) {
  if (shift == 7) return pairwise_nnz_avx2<8>(acc, out, nnz, base_chunk, half, qa);
  return pairwise_nnz_avx2<6>(acc, out, nnz, base_chunk, half, qa);
}
#elif defined(__wasm_simd128__)
template <int LeftShift>
void pairwise_wasm(const int16_t* acc, uint8_t* out, int half, int qa) {
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vqa = wasm_i16x8_splat(static_cast<int16_t>(qa));
  for (int i = 0; i < half; i += 16) {
    const v128_t a0 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + i), zero), vqa);
    const v128_t a1 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + i + 8), zero), vqa);
    const v128_t b0 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + half + i), zero), vqa);
    const v128_t b1 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + half + i + 8), zero), vqa);
    // q15mulr is (x * y + 2^14) >> 15, the same rounding as AVX2 mulhrs.
    const v128_t p0 = wasm_i16x8_q15mulr_sat(wasm_i16x8_shl(a0, LeftShift), b0);
    const v128_t p1 = wasm_i16x8_q15mulr_sat(wasm_i16x8_shl(a1, LeftShift), b1);
    wasm_v128_store(out + i, wasm_u8x16_narrow_i16x8(p0, p1));
  }
}
template <int LeftShift>
int pairwise_nnz_wasm(const int16_t* acc, uint8_t* out, uint16_t* nnz, int base_pair, int half, int qa) {
  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t vqa = wasm_i16x8_splat(static_cast<int16_t>(qa));
  int count = 0;
  for (int i = 0; i < half; i += 16) {
    const v128_t a0 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + i), zero), vqa);
    const v128_t a1 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + i + 8), zero), vqa);
    const v128_t b0 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + half + i), zero), vqa);
    const v128_t b1 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(acc + half + i + 8), zero), vqa);
    const v128_t p0 = wasm_i16x8_q15mulr_sat(wasm_i16x8_shl(a0, LeftShift), b0);
    const v128_t p1 = wasm_i16x8_q15mulr_sat(wasm_i16x8_shl(a1, LeftShift), b1);
    const v128_t packed = wasm_u8x16_narrow_i16x8(p0, p1);
    wasm_v128_store(out + i, packed);
    const unsigned mask = static_cast<unsigned>(wasm_i16x8_bitmask(wasm_i16x8_ne(packed, zero)));
    const v128_t idxs = wasm_i16x8_add(wasm_v128_load(kNnzLut.rows[mask]),
                                       wasm_i16x8_splat(static_cast<int16_t>(base_pair + (i >> 1))));
    wasm_v128_store(nnz + count, idxs);
    count += __builtin_popcount(mask);
  }
  return count;
}
void pairwise(const int16_t* acc, uint8_t* out, int half, int qa, int shift) {
  if (shift == 7) {
    pairwise_wasm<8>(acc, out, half, qa);
  } else {
    pairwise_wasm<6>(acc, out, half, qa);
  }
}
int pairwise_nnz(const int16_t* acc, uint8_t* out, uint16_t* nnz, int base_pair, int half, int qa, int shift) {
  if (shift == 7) return pairwise_nnz_wasm<8>(acc, out, nnz, base_pair, half, qa);
  return pairwise_nnz_wasm<6>(acc, out, nnz, base_pair, half, qa);
}
#else
void pairwise(const int16_t* acc, uint8_t* out, int half, int qa, int shift) {
  pairwise_scalar(acc, out, half, qa, shift);
}
#endif

// ---------------------------------------------------------------------------
// Layered head, step 2: sparse int8 first layer. in has n bytes (n % 64 == 0)
// read as n / 4 chunks of four; w is [n / 4][16][4]. Only non-zero chunks
// are visited. Two u8 * i8 products always fit int16 (2 * 127 * 128).

void l1_sparse_scalar(const uint8_t* in, int n, const int8_t* w, int32_t* out) {
  for (int j = 0; j < kL2; ++j) out[j] = 0;
  for (int c = 0; c < n / 4; ++c) {
    const uint8_t* x = in + 4 * c;
    if ((x[0] | x[1] | x[2] | x[3]) == 0) continue;
    const int8_t* wc = w + static_cast<std::size_t>(c) * kL2 * 4;
    for (int j = 0; j < kL2; ++j)
      for (int k = 0; k < 4; ++k) out[j] += static_cast<int32_t>(x[k]) * wc[j * 4 + k];
  }
}

#if defined(__AVX2__)
void l1_sparse_from_nnz(const uint8_t* in, const uint16_t* nnz, int count, const int8_t* w, int32_t* out) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i s0a = zero, s1a = zero, s0b = zero, s1b = zero;
  int i = 0;
  for (; i + 1 < count; i += 2) {
    const int c0 = nnz[i];
    const int c1 = nnz[i + 1];
    int32_t x0, x1;
    std::memcpy(&x0, in + 4 * c0, 4);
    std::memcpy(&x1, in + 4 * c1, 4);
    const __m256i xv0 = _mm256_set1_epi32(x0);
    const __m256i xv1 = _mm256_set1_epi32(x1);
    const int8_t* wc0 = w + static_cast<std::size_t>(c0) * kL2 * 4;
    const int8_t* wc1 = w + static_cast<std::size_t>(c1) * kL2 * 4;
    s0a = _mm256_add_epi32(
        s0a, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc0))),
                               ones));
    s1a = _mm256_add_epi32(
        s1a, _mm256_madd_epi16(
                 _mm256_maddubs_epi16(xv0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc0 + 32))), ones));
    s0b = _mm256_add_epi32(
        s0b, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc1))),
                               ones));
    s1b = _mm256_add_epi32(
        s1b, _mm256_madd_epi16(
                 _mm256_maddubs_epi16(xv1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc1 + 32))), ones));
  }
  __m256i s0 = _mm256_add_epi32(s0a, s0b);
  __m256i s1 = _mm256_add_epi32(s1a, s1b);
  if (i < count) {
    const int c = nnz[i];
    int32_t x;
    std::memcpy(&x, in + 4 * c, 4);
    const __m256i xv = _mm256_set1_epi32(x);
    const int8_t* wc = w + static_cast<std::size_t>(c) * kL2 * 4;
    s0 = _mm256_add_epi32(
        s0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc))),
                              ones));
    s1 = _mm256_add_epi32(
        s1, _mm256_madd_epi16(
                _mm256_maddubs_epi16(xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + 32))), ones));
  }
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), s0);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8), s1);
}
void l1_sparse(const uint8_t* in, int n, const int8_t* w, int32_t* out) {
  alignas(32) uint16_t nnz[NnueNet::kPer2MaxFt / 4 + 8];
  int count = 0;
  const __m256i zero = _mm256_setzero_si256();
  for (int c = 0; c < n / 4; c += 8) {
    const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + 4 * c));
    const unsigned mask =
        ~static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero)))) & 0xFFu;
    const __m128i idxs = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(kNnzLut.rows[mask])),
                                       _mm_set1_epi16(static_cast<int16_t>(c)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + count), idxs);
    count += __builtin_popcount(mask);
  }
  l1_sparse_from_nnz(in, nnz, count, w, out);
}
#else
void l1_sparse(const uint8_t* in, int n, const int8_t* w, int32_t* out) { l1_sparse_scalar(in, n, w, out); }
#endif

// The WASM kernel: inputs in pairs, int16 weights [n / 2][16][2]. A non-zero
// pair costs four i32x4.dot_i16x8 (eight multiply-adds each) and nothing
// else; pairs skip more zeros than chunks of four.
#if defined(__wasm_simd128__)
void l1_sparse_pairs_from_nnz(const uint8_t* in, const uint16_t* nnz, int count, const int16_t* w, int32_t* out) {
  v128_t s0 = wasm_i32x4_splat(0), s1 = s0, s2 = s0, s3 = s0;
  for (int i = 0; i < count; ++i) {
    const int p = nnz[i];
    // i16 lanes x0 x1 x0 x1 ...
    const v128_t xv = wasm_i32x4_splat(static_cast<int32_t>(in[2 * p]) | (static_cast<int32_t>(in[2 * p + 1]) << 16));
    const int16_t* wp = w + static_cast<std::size_t>(p) * kL2 * 2;
    s0 = wasm_i32x4_add(s0, wasm_i32x4_dot_i16x8(xv, wasm_v128_load(wp)));
    s1 = wasm_i32x4_add(s1, wasm_i32x4_dot_i16x8(xv, wasm_v128_load(wp + 8)));
    s2 = wasm_i32x4_add(s2, wasm_i32x4_dot_i16x8(xv, wasm_v128_load(wp + 16)));
    s3 = wasm_i32x4_add(s3, wasm_i32x4_dot_i16x8(xv, wasm_v128_load(wp + 24)));
  }
  wasm_v128_store(out, s0);
  wasm_v128_store(out + 4, s1);
  wasm_v128_store(out + 8, s2);
  wasm_v128_store(out + 12, s3);
}
void l1_sparse_pairs(const uint8_t* in, int n, const int16_t* w, int32_t* out) {
  alignas(16) uint16_t nnz[NnueNet::kPer2MaxFt / 2 + 8];
  int count = 0;
  const v128_t zero = wasm_i16x8_splat(0);
  for (int p = 0; p < n / 2; p += 8) {
    const unsigned mask = static_cast<unsigned>(wasm_i16x8_bitmask(wasm_i16x8_ne(wasm_v128_load(in + 2 * p), zero)));
    const v128_t idxs =
        wasm_i16x8_add(wasm_v128_load(kNnzLut.rows[mask]), wasm_i16x8_splat(static_cast<int16_t>(p)));
    wasm_v128_store(nnz + count, idxs);
    count += __builtin_popcount(mask);
  }
  l1_sparse_pairs_from_nnz(in, nnz, count, w, out);
}
#else
void l1_sparse_pairs(const uint8_t* in, int n, const int16_t* w, int32_t* out) {
  for (int j = 0; j < kL2; ++j) out[j] = 0;
  for (int p = 0; p < n / 2; ++p) {
    if ((in[2 * p] | in[2 * p + 1]) == 0) continue;
    const int16_t* wp = w + static_cast<std::size_t>(p) * kL2 * 2;
    for (int j = 0; j < kL2; ++j) out[j] += in[2 * p] * wp[2 * j] + in[2 * p + 1] * wp[2 * j + 1];
  }
}
#endif

// [n / 4][16][4] int8 -> [n / 2][16][2] int16, for l1_sparse_pairs.
std::vector<int16_t> chunks_to_pairs(const int8_t* w, int n) {
  std::vector<int16_t> out(static_cast<std::size_t>(n) * kL2);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < kL2; ++j)
      out[(static_cast<std::size_t>(i / 2) * kL2 + j) * 2 + i % 2] = w[(static_cast<std::size_t>(i / 4) * kL2 + j) * 4 + i % 4];
  return out;
}

struct MemReader {
  const uint8_t* ptr;
  std::size_t rem;

  bool read(void* dst, std::size_t n) {
    if (n > rem) return false;
    std::memcpy(dst, ptr, n);
    ptr += n;
    rem -= n;
    return true;
  }

  template <typename T>
  bool read_vec(std::vector<T>& v, std::size_t n) {
    const std::size_t bytes = n * sizeof(T);
    if (bytes > rem) return false;
    v.resize(n);
    std::memcpy(v.data(), ptr, bytes);
    ptr += bytes;
    rem -= bytes;
    return true;
  }
};

}  // namespace

std::array<uint8_t, 64> per2_expand_layout(const std::array<uint8_t, 32>& layout) {
  static constexpr int kFold[8] = {0, 1, 2, 3, 3, 2, 1, 0};
  std::array<uint8_t, 64> expanded{};
  for (int sq = 0; sq < 64; ++sq) expanded[sq] = layout[(sq / 8) * 4 + kFold[sq % 8]];
  return expanded;
}

bool Nnue::load_per2(std::FILE* in, uint64_t file_size) {
  if (file_size < 8) return false;
  const std::size_t body_len = static_cast<std::size_t>(file_size - 8);
  std::vector<uint8_t> buf(body_len);
  if (body_len > 0 && std::fread(buf.data(), 1, body_len, in) != body_len) return false;
  return load_per2_bytes(buf.data(), body_len);
}

bool Nnue::load_per2_bytes(const uint8_t* body, std::size_t body_len) {
  MemReader in{body, body_len};
  int32_t h[11]{};
  std::array<uint8_t, 32> layout{};
  if (!in.read(h, sizeof(h)) || !in.read(layout.data(), 32)) return false;
  const int version = h[0], arch = h[1], ft = h[2], in_buckets = h[3], out_buckets = h[4];
  const int l2 = h[5], l3 = h[6], qa = h[7], qb = h[8], scale = h[9], shift = h[10];
  if ((version < 1 || version > 6) || (arch < 0 || arch > 5)) return false;
  if (version == 3 && arch != 2) return false;
  if (version == 4 && arch != 3) return false;
  if (version == 5 && arch != 4) return false;
  if (version == 6 && arch != 5) return false;
  if (version < 3 && arch >= 2) return false;
  if (ft < 64 || ft > NnueNet::kPer2MaxFt || ft % 64 != 0) return false;
  if (in_buckets < 1 || in_buckets > NnueNet::kPer2MaxInBuckets) return false;
  if (out_buckets != 1 && out_buckets != NnueNet::kPer1Buckets && out_buckets != NnueNet::kPer2MaxOutBuckets)
    return false;
  if (version < 3 && out_buckets == NnueNet::kPer2MaxOutBuckets) return false;
  if ((version >= 3) && out_buckets != NnueNet::kPer1Buckets && out_buckets != NnueNet::kPer2MaxOutBuckets)
    return false;
  if (qa <= 0 || qb <= 0 || scale <= 0) return false;
  int max_bucket = 0;
  for (const uint8_t b : layout) max_bucket = std::max<int>(max_bucket, b);
  if (max_bucket + 1 != in_buckets) return false;
  const bool is_v3 = version == 3;
  const bool is_v4 = version == 4;
  const bool is_v5 = version == 5;
  const bool is_v6 = version == 6;
  const bool has_v3_head = is_v3 || is_v4 || is_v5 || is_v6;
  const bool has_pp3 = is_v5 || is_v6;
  const int extra_feats = is_v6 ? NnueNet::kPer2V6ExtraFeatures : (is_v5 ? NnueNet::kPer2PP3Features : 0);
  const bool i8_w0 = version >= 2;
  const bool layered = arch >= 1;
  const int l2_in = has_v3_head ? NnueNet::kPer2L2V3In : kL2;
  if (layered) {
    // v1: qa=255, shift=9 -> ((a << 6) * b + 2^14) >> 15 <= 127.
    // v2/v3/v4: qa=127, shift=7 -> ((a << 8) * b + 2^14) >> 15 <= 126.
    if (l2 != kL2 || l3 != kL3) return false;
    if (i8_w0 ? (qa != 127 || shift != 7) : (qa != 255 || shift != 9)) return false;
  } else if (l2 != 0 || l3 != 0 || shift != 0 || qa > (i8_w0 ? 127 : 32767)) {
    return false;
  }

  int32_t v4_rank = 0;
  int32_t v4_uv_mul = 0;
  int32_t v4_reserved = 0;
  if (is_v4) {
    int32_t sub[3]{};
    if (!in.read(sub, sizeof(sub))) return false;
    v4_rank = sub[0];
    v4_uv_mul = sub[1];
    v4_reserved = sub[2];
    if (v4_rank < 1 || v4_rank > 128 || v4_reserved != 0) return false;
  }

  const uint64_t ftu = static_cast<uint64_t>(ft);
  const uint64_t obu = static_cast<uint64_t>(out_buckets);
  const uint64_t w0_bytes =
      is_v4 ? (static_cast<uint64_t>(NnueNet::kFeatures) * ftu +
               static_cast<uint64_t>(in_buckets) * NnueNet::kFeatures * static_cast<uint64_t>(v4_rank) +
               ftu * static_cast<uint64_t>(v4_rank))
            : ((((is_v3 || is_v5 || is_v6) && in_buckets > 1) ? static_cast<uint64_t>(in_buckets + 1) : static_cast<uint64_t>(in_buckets)) *
               NnueNet::kFeatures * ftu * (i8_w0 ? 1 : 2));
  const uint64_t pp3_bytes = static_cast<uint64_t>(extra_feats) * ftu;
  const uint64_t psqt_blocks =
      (has_v3_head && (is_v4 || in_buckets > 1)) ? static_cast<uint64_t>(in_buckets + 1) : static_cast<uint64_t>(in_buckets);
  const uint64_t psqt_bytes =
      has_v3_head
          ? (psqt_blocks * NnueNet::kFeatures + static_cast<uint64_t>(extra_feats)) *
                obu * 2
          : 0;
  uint64_t expected_body = sizeof(h) + 32 + (is_v4 ? 12ULL : 0ULL) + w0_bytes + pp3_bytes + ftu * 2 + psqt_bytes;
  expected_body += layered
                       ? obu * kL2 * ftu + obu * kL2 * 4 + obu * kL3 * static_cast<uint64_t>(l2_in) * 4 +
                             obu * kL3 * 4 + obu * kL3 * 4 + obu * 4
                       : obu * 2 * ftu * 2 + obu * 4;
  if (body_len != expected_body) return false;

  NnueNet next{};
  next.per1 = true;
  next.per2 = true;
  next.per2_layered = layered;
  next.per2_v3 = has_v3_head;
  next.per2_has_psqt = has_v3_head;
  next.per2_has_pp3 = has_pp3;
  next.per2_has_psk = is_v6;
  next.per2_i8 = i8_w0;
  next.per1_ft = ft;
  next.per1_qa = qa;
  next.per1_qb = qb;
  next.per1_scale = scale;
  next.per1_out_buckets = out_buckets;
  next.per2_in_buckets = in_buckets;
  next.per2_pair_shift = shift;
  next.per2_layout = layout;
  next.per2_bucket = per2_expand_layout(layout);
  const std::size_t w0_count = static_cast<std::size_t>(in_buckets) * NnueNet::kFeatures * ft;
  if (is_v4) {
    const std::size_t base_count = static_cast<std::size_t>(NnueNet::kFeatures) * ft;
    const std::size_t u_count = static_cast<std::size_t>(in_buckets) * NnueNet::kFeatures * static_cast<std::size_t>(v4_rank);
    const std::size_t v_count = static_cast<std::size_t>(ft) * static_cast<std::size_t>(v4_rank);
    std::vector<int8_t> w0_base;
    std::vector<int8_t> w0_u;
    std::vector<int8_t> w0_v;
    if (!in.read_vec(w0_base, base_count) || !in.read_vec(w0_u, u_count) || !in.read_vec(w0_v, v_count)) return false;
    next.per2_w0_i8.resize(w0_count);
    for (int b = 0; b < in_buckets; ++b) {
      for (int f = 0; f < NnueNet::kFeatures; ++f) {
        const int8_t* u_row =
            w0_u.data() + (static_cast<std::size_t>(b) * NnueNet::kFeatures + static_cast<std::size_t>(f)) * v4_rank;
        const int8_t* base_row = w0_base.data() + static_cast<std::size_t>(f) * ft;
        int8_t* dst_row = next.per2_w0_i8.data() +
                          (static_cast<std::size_t>(b) * NnueNet::kFeatures + static_cast<std::size_t>(f)) * ft;
        for (int h_i = 0; h_i < ft; ++h_i) {
          const int8_t* v_row = w0_v.data() + static_cast<std::size_t>(h_i) * v4_rank;
          int32_t dot = 0;
          for (int r = 0; r < v4_rank; ++r) dot += static_cast<int32_t>(u_row[r]) * static_cast<int32_t>(v_row[r]);
          const int64_t prod = static_cast<int64_t>(dot) * static_cast<int64_t>(v4_uv_mul);
          const int delta = static_cast<int>((prod + (prod >= 0 ? (1LL << 19) : -(1LL << 19))) / (1LL << 20));
          dst_row[h_i] = static_cast<int8_t>(std::clamp(static_cast<int>(base_row[h_i]) + delta, -127, 127));
        }
      }
    }
  } else if ((is_v3 || is_v5 || is_v6) && in_buckets > 1) {
    const std::size_t base_count = static_cast<std::size_t>(NnueNet::kFeatures) * ft;
    std::vector<int8_t> w0_base;
    std::vector<int8_t> w0_delta;
    if (!in.read_vec(w0_base, base_count) || !in.read_vec(w0_delta, w0_count)) return false;
    next.per2_w0_i8.resize(w0_count);
    for (int b = 0; b < in_buckets; ++b) {
      const std::size_t boff = static_cast<std::size_t>(b) * base_count;
      for (std::size_t i = 0; i < base_count; ++i) {
        const int v = static_cast<int>(w0_base[i]) + static_cast<int>(w0_delta[boff + i]);
        next.per2_w0_i8[boff + i] = static_cast<int8_t>(std::clamp(v, -127, 127));
      }
    }
  } else if (i8_w0) {
    if (!in.read_vec(next.per2_w0_i8, w0_count)) return false;
  } else {
    if (!in.read_vec(next.per2_w0, w0_count)) return false;
  }
  if (has_pp3) {
    if (!in.read_vec(next.per2_pp3_w0, static_cast<std::size_t>(extra_feats) * ft)) return false;
  }
  if (!in.read(next.per1_b0.data(), static_cast<std::size_t>(ft) * 2)) return false;
  if (has_v3_head) {
    const std::size_t psqt_base_count = static_cast<std::size_t>(NnueNet::kFeatures) * static_cast<std::size_t>(out_buckets);
    const std::size_t psqt_count = static_cast<std::size_t>(in_buckets) * psqt_base_count;
    if (is_v4 || in_buckets > 1) {
      std::vector<int16_t> psqt_base;
      std::vector<int16_t> psqt_delta;
      if (!in.read_vec(psqt_base, psqt_base_count) || !in.read_vec(psqt_delta, psqt_count)) return false;
      next.per2_psqt.resize(psqt_count);
      for (int b = 0; b < in_buckets; ++b) {
        const std::size_t boff = static_cast<std::size_t>(b) * psqt_base_count;
        for (std::size_t i = 0; i < psqt_base_count; ++i) {
          const int v = static_cast<int>(psqt_base[i]) + static_cast<int>(psqt_delta[boff + i]);
          next.per2_psqt[boff + i] = static_cast<int16_t>(std::clamp(v, -32768, 32767));
        }
      }
    } else {
      if (!in.read_vec(next.per2_psqt, psqt_count)) return false;
    }
    if (has_pp3) {
      if (!in.read_vec(next.per2_pp3_psqt, static_cast<std::size_t>(extra_feats) * static_cast<std::size_t>(out_buckets)))
        return false;
    }
  }
  if (!layered) {
    if (!in.read_vec(next.per1_simple_w1, static_cast<std::size_t>(out_buckets) * 2 * ft)) return false;
    if (!in.read(next.per1_simple_b1.data(), static_cast<std::size_t>(out_buckets) * 4)) return false;
    next.per1_fast = qa <= 255 && std::all_of(next.per1_simple_w1.begin(), next.per1_simple_w1.end(),
                                              [](int16_t w) { return w >= -127 && w <= 127; });
  } else {
    std::vector<int8_t> l1w_file;
    std::vector<float> l2w_file;
    if (!in.read_vec(l1w_file, static_cast<std::size_t>(out_buckets) * kL2 * ft) ||
        !in.read_vec(next.per2_l1b, static_cast<std::size_t>(out_buckets) * kL2) ||
        !in.read_vec(l2w_file, static_cast<std::size_t>(out_buckets) * kL3 * l2_in) ||
        !in.read_vec(next.per2_l2b, static_cast<std::size_t>(out_buckets) * kL3) ||
        !in.read_vec(next.per2_l3w, static_cast<std::size_t>(out_buckets) * kL3) ||
        !in.read_vec(next.per2_l3b, static_cast<std::size_t>(out_buckets)))
      return false;
    // [bucket][output][input] -> [bucket][input / 4][output][input % 4]
    next.per2_l1w.resize(l1w_file.size());
    for (int b = 0; b < out_buckets; ++b)
      for (int j = 0; j < kL2; ++j)
        for (int i = 0; i < ft; ++i)
          next.per2_l1w[((static_cast<std::size_t>(b) * (ft / 4) + i / 4) * kL2 + j) * 4 + i % 4] =
              l1w_file[(static_cast<std::size_t>(b) * kL2 + j) * ft + i];
    // [bucket][output][input] -> [bucket][input][output]
    next.per2_l2w.resize(l2w_file.size());
    for (int b = 0; b < out_buckets; ++b)
      for (int k = 0; k < kL3; ++k)
        for (int j = 0; j < l2_in; ++j)
          next.per2_l2w[(static_cast<std::size_t>(b) * l2_in + j) * kL3 + k] =
              l2w_file[(static_cast<std::size_t>(b) * kL3 + k) * l2_in + j];
#if defined(__wasm_simd128__)
    next.per2_l1w16.reserve(next.per2_l1w.size());
    for (int b = 0; b < out_buckets; ++b) {
      const auto pairs = chunks_to_pairs(next.per2_l1w.data() + static_cast<std::size_t>(b) * ft * kL2, ft);
      next.per2_l1w16.insert(next.per2_l1w16.end(), pairs.begin(), pairs.end());
    }
#endif
    next.per2_l1_dequant = static_cast<float>(static_cast<double>(1 << shift) /
                                              (static_cast<double>(qa) * qa * qb));
  }
  next.loaded = true;
  net_ = std::move(next);
  set_enabled(enabled_);
  return true;
}

void Nnue::per2_set_king(NnueAccumulator& acc, Color perspective, Square king) const {
  const int oriented = perspective == WHITE ? static_cast<int>(king) : (static_cast<int>(king) ^ 56);
  acc.king_bucket[perspective] = net_.per2_bucket[oriented];
  acc.mirror[perspective] = static_cast<uint8_t>(per2_mirror(perspective, king));
  acc.king_sq[perspective] = static_cast<uint8_t>(king);
}

void Nnue::per2_add(NnueAccumulator& acc, Piece pc, Square sq) const {
  ++acc.piece_count;
  const int ft = net_.per1_ft;
  const int fw = per2_feature(WHITE, acc.king_bucket[WHITE], acc.mirror[WHITE], pc, sq);
  const int fb = per2_feature(BLACK, acc.king_bucket[BLACK], acc.mirror[BLACK], pc, sq);
  if (net_.per2_i8) {
    const int8_t* w0 = net_.per2_w0_i8.data();
    add2_i8(acc.per1[WHITE].data(), acc.per1[BLACK].data(), w0 + static_cast<std::size_t>(fw) * ft,
            w0 + static_cast<std::size_t>(fb) * ft, ft);
  } else {
    const int16_t* w0 = net_.per2_w0.data();
    add2(acc.per1[WHITE].data(), acc.per1[BLACK].data(), w0 + static_cast<std::size_t>(fw) * ft,
         w0 + static_cast<std::size_t>(fb) * ft, ft);
  }
  if (net_.per2_has_psqt) {
    const int ob = net_.per1_out_buckets;
    const int16_t* pw = net_.per2_psqt.data() + static_cast<std::size_t>(fw) * ob;
    const int16_t* pb = net_.per2_psqt.data() + static_cast<std::size_t>(fb) * ob;
    for (int k = 0; k < ob; ++k) {
      acc.psqt[WHITE][k] += pw[k];
      acc.psqt[BLACK][k] += pb[k];
    }
  }
}

void Nnue::per2_remove(NnueAccumulator& acc, Piece pc, Square sq) const {
  if (acc.piece_count) --acc.piece_count;
  const int ft = net_.per1_ft;
  const int fw = per2_feature(WHITE, acc.king_bucket[WHITE], acc.mirror[WHITE], pc, sq);
  const int fb = per2_feature(BLACK, acc.king_bucket[BLACK], acc.mirror[BLACK], pc, sq);
  if (net_.per2_i8) {
    const int8_t* w0 = net_.per2_w0_i8.data();
    sub2_i8(acc.per1[WHITE].data(), acc.per1[BLACK].data(), w0 + static_cast<std::size_t>(fw) * ft,
            w0 + static_cast<std::size_t>(fb) * ft, ft);
  } else {
    const int16_t* w0 = net_.per2_w0.data();
    sub2(acc.per1[WHITE].data(), acc.per1[BLACK].data(), w0 + static_cast<std::size_t>(fw) * ft,
         w0 + static_cast<std::size_t>(fb) * ft, ft);
  }
  if (net_.per2_has_psqt) {
    const int ob = net_.per1_out_buckets;
    const int16_t* pw = net_.per2_psqt.data() + static_cast<std::size_t>(fw) * ob;
    const int16_t* pb = net_.per2_psqt.data() + static_cast<std::size_t>(fb) * ob;
    for (int k = 0; k < ob; ++k) {
      acc.psqt[WHITE][k] -= pw[k];
      acc.psqt[BLACK][k] -= pb[k];
    }
  }
}

void Nnue::per2_king_move(NnueAccumulator& acc, const Position& pos, Piece king, Square from, Square to) const {
  const Color us = color_of(king);
  const Color them = ~us;
  const int ft = net_.per1_ft;
  auto update_side = [&](Color p) {
    const int feat_from = per2_feature(p, acc.king_bucket[p], acc.mirror[p], king, from);
    const int feat_to = per2_feature(p, acc.king_bucket[p], acc.mirror[p], king, to);
    const std::size_t f_from = static_cast<std::size_t>(feat_from) * ft;
    const std::size_t f_to = static_cast<std::size_t>(feat_to) * ft;
    if (net_.per2_i8) {
      sub_col_i8(acc.per1[p].data(), net_.per2_w0_i8.data() + f_from, ft);
      add_col_i8(acc.per1[p].data(), net_.per2_w0_i8.data() + f_to, ft);
    } else {
      sub_col(acc.per1[p].data(), net_.per2_w0.data() + f_from, ft);
      add_col(acc.per1[p].data(), net_.per2_w0.data() + f_to, ft);
    }
    if (net_.per2_has_psqt) {
      const int ob = net_.per1_out_buckets;
      const int16_t* pf = net_.per2_psqt.data() + static_cast<std::size_t>(feat_from) * ob;
      const int16_t* pt = net_.per2_psqt.data() + static_cast<std::size_t>(feat_to) * ob;
      for (int k = 0; k < ob; ++k) acc.psqt[p][k] += pt[k] - pf[k];
    }
  };
  // For the other side this king is an ordinary piece.
  update_side(them);
  const int oriented = us == WHITE ? static_cast<int>(to) : (static_cast<int>(to) ^ 56);
  if (net_.per2_bucket[oriented] == acc.king_bucket[us] &&
      static_cast<uint8_t>(per2_mirror(us, to)) == acc.mirror[us]) {
    update_side(us);
    return;
  }
  per2_refresh_perspective(pos, acc, us);
}

void Nnue::per2_refresh_perspective(const Position& pos, NnueAccumulator& acc, Color perspective) const {
  per2_set_king(acc, perspective, pos.king_square(perspective));
  const int ft = net_.per1_ft;
  const int buckets = net_.per2_in_buckets;
  NnueRefreshCache& cache = pos.nnue_cache();
  const int slots = 2 * buckets * 2;
  if (cache.serial != net_.serial || cache.ft != ft || cache.slots != slots) {
    cache.serial = net_.serial;
    cache.ft = ft;
    cache.slots = slots;
    cache.acc.resize(static_cast<std::size_t>(slots) * ft);
    for (int s = 0; s < slots; ++s)
      std::copy(net_.per1_b0.begin(), net_.per1_b0.begin() + ft, cache.acc.begin() + static_cast<std::ptrdiff_t>(s) * ft);
    cache.psqt.assign(slots, std::array<int32_t, NnueNet::kPer2MaxOutBuckets>{});
    cache.pieces.assign(slots, std::array<Bitboard, 12>{});
  }
  const int bucket = acc.king_bucket[perspective];
  const int mirror = acc.mirror[perspective];
  const int slot = (static_cast<int>(perspective) * buckets + bucket) * 2 + (mirror ? 1 : 0);
  int16_t* entry = cache.acc.data() + static_cast<std::size_t>(slot) * ft;
  auto& psqt_entry = cache.psqt[slot];
  auto& seen = cache.pieces[slot];
  if (net_.per2_i8) {
    const int ob = net_.per1_out_buckets;
    const int8_t* w0 = net_.per2_w0_i8.data();
    const int16_t* psqt = net_.per2_has_psqt ? net_.per2_psqt.data() : nullptr;
    const std::array<Bitboard, 2> prev_pawns = {seen[W_PAWN], seen[B_PAWN]};
    const std::array<uint8_t, 2> prev_ksq = {
        seen[W_KING] ? static_cast<uint8_t>(lsb(seen[W_KING])) : static_cast<uint8_t>(64),
        seen[B_KING] ? static_cast<uint8_t>(lsb(seen[B_KING])) : static_cast<uint8_t>(64),
    };
    for (int c = WHITE; c <= BLACK; ++c) {
      for (int pt = PAWN; pt <= KING; ++pt) {
        const Piece pc = make_piece(static_cast<Color>(c), static_cast<PieceType>(pt));
        const Bitboard now = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(pt));
        Bitboard added = now & ~seen[pc];
        Bitboard removed = seen[pc] & ~now;
        seen[pc] = now;
        while (added) {
          const Square sq = pop_lsb(added);
          const int feat = per2_feature(perspective, bucket, mirror, pc, sq);
          add_col_i8(entry, w0 + static_cast<std::size_t>(feat) * ft, ft);
          if (psqt) {
            const int16_t* pcol = psqt + static_cast<std::size_t>(feat) * ob;
            for (int k = 0; k < ob; ++k) psqt_entry[k] += pcol[k];
          }
        }
        while (removed) {
          const Square sq = pop_lsb(removed);
          const int feat = per2_feature(perspective, bucket, mirror, pc, sq);
          sub_col_i8(entry, w0 + static_cast<std::size_t>(feat) * ft, ft);
          if (psqt) {
            const int16_t* pcol = psqt + static_cast<std::size_t>(feat) * ob;
            for (int k = 0; k < ob; ++k) psqt_entry[k] -= pcol[k];
          }
        }
      }
    }
    if (net_.per2_has_pp3) {
      const std::array<Bitboard, 2> curr_pawns = {pos.pieces(WHITE, PAWN), pos.pieces(BLACK, PAWN)};
      const bool pawns_changed = (prev_pawns[WHITE] != curr_pawns[WHITE] || prev_pawns[BLACK] != curr_pawns[BLACK]);
      const int8_t* pp3 = net_.per2_pp3_w0.data();
      const int16_t* pp3_psqt = net_.per2_pp3_psqt.data();
      auto sub_extra = [&](int f) {
        sub_col_i8(entry, pp3 + static_cast<std::size_t>(f) * ft, ft);
        const int16_t* pcol = pp3_psqt + static_cast<std::size_t>(f) * ob;
        for (int k = 0; k < ob; ++k) psqt_entry[k] -= pcol[k];
      };
      auto add_extra = [&](int f) {
        add_col_i8(entry, pp3 + static_cast<std::size_t>(f) * ft, ft);
        const int16_t* pcol = pp3_psqt + static_cast<std::size_t>(f) * ob;
        for (int k = 0; k < ob; ++k) psqt_entry[k] += pcol[k];
      };
      if (pawns_changed) {
        pp3_emit_diff(perspective, mirror, prev_pawns, curr_pawns, sub_extra, add_extra);
        if (net_.per2_has_psk) {
          pstruct_emit_diff(perspective, mirror, prev_pawns, curr_pawns, sub_extra, add_extra);
        }
      }
      if (net_.per2_has_psk) {
        const std::array<uint8_t, 2> curr_ksq = {static_cast<uint8_t>(pos.king_square(WHITE)),
                                                 static_cast<uint8_t>(pos.king_square(BLACK))};
        if (pawns_changed || prev_ksq[WHITE] != curr_ksq[WHITE] || prev_ksq[BLACK] != curr_ksq[BLACK]) {
          kshield_emit_diff(perspective, prev_ksq, prev_pawns, curr_ksq, curr_pawns, sub_extra, add_extra);
        }
      }
    }
  } else {
    const int16_t* w0 = net_.per2_w0.data();
    for (int c = WHITE; c <= BLACK; ++c) {
      for (int pt = PAWN; pt <= KING; ++pt) {
        const Piece pc = make_piece(static_cast<Color>(c), static_cast<PieceType>(pt));
        const Bitboard now = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(pt));
        Bitboard added = now & ~seen[pc];
        Bitboard removed = seen[pc] & ~now;
        seen[pc] = now;
        while (added) {
          const Square sq = pop_lsb(added);
          add_col(entry, w0 + static_cast<std::size_t>(per2_feature(perspective, bucket, mirror, pc, sq)) * ft, ft);
        }
        while (removed) {
          const Square sq = pop_lsb(removed);
          sub_col(entry, w0 + static_cast<std::size_t>(per2_feature(perspective, bucket, mirror, pc, sq)) * ft, ft);
        }
      }
    }
  }
  std::memcpy(acc.per1[perspective].data(), entry, static_cast<std::size_t>(ft) * sizeof(int16_t));
  if (net_.per2_has_psqt) acc.psqt[perspective] = psqt_entry;
}

void Nnue::per2_refresh(const Position& pos, NnueAccumulator& acc) const {
  acc.threats_valid = false;
  acc.piece_count = static_cast<uint8_t>(popcount(pos.occupied()));
  acc.pawns[WHITE] = pos.pieces(WHITE, PAWN);
  acc.pawns[BLACK] = pos.pieces(BLACK, PAWN);
  acc.king_sq[WHITE] = static_cast<uint8_t>(pos.king_square(WHITE));
  acc.king_sq[BLACK] = static_cast<uint8_t>(pos.king_square(BLACK));
  acc.has_queens = pos.pieces(QUEEN) != 0 ? 1 : 0;
  per2_refresh_perspective(pos, acc, WHITE);
  per2_refresh_perspective(pos, acc, BLACK);
}

void Nnue::materialize(const Position& pos, std::vector<NnueAccNode>& stack, int ply) const {
  const int ft = net_.per1_ft;
  const bool is_per2 = net_.per2;
  const bool is_i8 = is_per2 && net_.per2_i8;
  const int16_t* w0_16 = is_per2 ? net_.per2_w0.data() : net_.per1_w0.data();
  const int8_t* w0_8 = is_i8 ? net_.per2_w0_i8.data() : nullptr;

  for (int p_idx = 0; p_idx < 2; ++p_idx) {
    const Color p = static_cast<Color>(p_idx);
    if (stack[ply].computed[p]) continue;

    int anc = ply;
    bool need_refresh = false;
    while (anc > 0 && !stack[anc].computed[p]) {
      if (stack[anc].needs_refresh[p]) {
        need_refresh = true;
        break;
      }
      --anc;
    }

    if (need_refresh || !stack[anc].computed[p]) {
      if (is_per2) {
        per2_refresh_perspective(pos, stack[ply].acc, p);
      } else {
        int16_t* dst = stack[ply].acc.per1[p].data();
        std::copy(net_.per1_b0.begin(), net_.per1_b0.begin() + ft, dst);
        for (int sq = 0; sq < SQUARE_NB; ++sq) {
          const Piece pc = pos.piece_on(static_cast<Square>(sq));
          if (pc == NO_PIECE) continue;
          const int f = per1_feature(p, pc, static_cast<Square>(sq));
          add_col(dst, w0_16 + static_cast<std::size_t>(f) * ft, ft);
        }
      }
      stack[ply].computed[p] = true;
      continue;
    }

    if (is_i8) {
      const int ob = net_.per1_out_buckets;
      const int16_t* psqt = net_.per2_has_psqt ? net_.per2_psqt.data() : nullptr;
      for (int i = anc + 1; i <= ply; ++i) {
        const NnueDirtyPieces& d = stack[i].dirty;
        const int16_t* src = stack[i - 1].acc.per1[p].data();
        int16_t* dst = stack[i].acc.per1[p].data();
        const int bucket = stack[i].acc.king_bucket[p];
        const int mirror = stack[i].acc.mirror[p];
        auto feat = [&](Piece pc, Square sq) -> int { return per2_feature(p, bucket, mirror, pc, sq); };
        auto col = [&](int f) -> const int8_t* { return w0_8 + static_cast<std::size_t>(f) * ft; };
        auto pcol = [&](int f) -> const int16_t* {
          return psqt ? (psqt + static_cast<std::size_t>(f) * ob) : nullptr;
        };
        RowListsI8 rows;
        for (int j = 0; j < d.num_sub; ++j) {
          const int f = feat(d.sub_pc[j], d.sub_sq[j]);
          rows.push_sub(col(f), pcol(f));
        }
        for (int j = 0; j < d.num_add; ++j) {
          const int f = feat(d.add_pc[j], d.add_sq[j]);
          rows.push_add(col(f), pcol(f));
        }
        if (net_.per2_has_pp3) {
          const bool pawns_changed = (stack[i - 1].acc.pawns[WHITE] != stack[i].acc.pawns[WHITE] ||
                                      stack[i - 1].acc.pawns[BLACK] != stack[i].acc.pawns[BLACK]);
          const bool king_changed = (stack[i - 1].acc.king_sq[WHITE] != stack[i].acc.king_sq[WHITE] ||
                                     stack[i - 1].acc.king_sq[BLACK] != stack[i].acc.king_sq[BLACK]);
          const int8_t* pp3 = net_.per2_pp3_w0.data();
          const int16_t* pp3_psqt = net_.per2_pp3_psqt.data();
          auto push_s = [&](int f) { rows.push_sub(pp3 + static_cast<std::size_t>(f) * ft, pp3_psqt + static_cast<std::size_t>(f) * ob); };
          auto push_a = [&](int f) { rows.push_add(pp3 + static_cast<std::size_t>(f) * ft, pp3_psqt + static_cast<std::size_t>(f) * ob); };
          if (pawns_changed) {
            pp3_emit_diff(p, mirror, stack[i - 1].acc.pawns, stack[i].acc.pawns, push_s, push_a);
            if (net_.per2_has_psk) {
              pstruct_emit_diff(p, mirror, stack[i - 1].acc.pawns, stack[i].acc.pawns, push_s, push_a);
            }
          }
          if (net_.per2_has_psk && (pawns_changed || king_changed)) {
            kshield_emit_diff(p, stack[i - 1].acc.king_sq, stack[i - 1].acc.pawns,
                              stack[i].acc.king_sq, stack[i].acc.pawns, push_s, push_a);
          }
        }
        apply_row_lists_i8(dst, src, rows, ft);
        if (psqt) {
          apply_psqt_lists(stack[i].acc.psqt[p].data(), stack[i - 1].acc.psqt[p].data(), rows, ob);
        }
        stack[i].computed[p] = true;
      }
    } else {
      for (int i = anc + 1; i <= ply; ++i) {
        const NnueDirtyPieces& d = stack[i].dirty;
        const int16_t* src = stack[i - 1].acc.per1[p].data();
        int16_t* dst = stack[i].acc.per1[p].data();
        const int bucket = is_per2 ? stack[i].acc.king_bucket[p] : 0;
        const int mirror = is_per2 ? stack[i].acc.mirror[p] : 0;
        auto col = [&](Piece pc, Square sq) -> const int16_t* {
          const int f = is_per2 ? per2_feature(p, bucket, mirror, pc, sq) : per1_feature(p, pc, sq);
          return w0_16 + static_cast<std::size_t>(f) * ft;
        };
        if (d.num_sub == 1 && d.num_add == 1) {
          sub1_add1(dst, src, col(d.sub_pc[0], d.sub_sq[0]), col(d.add_pc[0], d.add_sq[0]), ft);
        } else if (d.num_sub == 2 && d.num_add == 1) {
          sub2_add1(dst, src, col(d.sub_pc[0], d.sub_sq[0]), col(d.sub_pc[1], d.sub_sq[1]),
                    col(d.add_pc[0], d.add_sq[0]), ft);
        } else if (d.num_sub == 2 && d.num_add == 2) {
          sub2_add2(dst, src, col(d.sub_pc[0], d.sub_sq[0]), col(d.sub_pc[1], d.sub_sq[1]),
                    col(d.add_pc[0], d.add_sq[0]), col(d.add_pc[1], d.add_sq[1]), ft);
        }
        stack[i].computed[p] = true;
      }
    }
  }
}

int Nnue::per2_evaluate(const NnueAccumulator& acc, Color stm) const {
  const int ft = net_.per1_ft;
  const int qa = net_.per1_qa;
  const int bucket = per2_output_bucket(acc, net_.per1_out_buckets);
  if (!net_.per2_layered) {
    const int qb = net_.per1_qb;
    const int16_t* w1 = net_.per1_simple_w1.data() + static_cast<std::size_t>(bucket) * (2 * ft);
    int64_t sum = screlu_dot(acc.per1[stm].data(), w1, ft, qa, net_.per1_fast) +
                  screlu_dot(acc.per1[~stm].data(), w1 + ft, ft, qa, net_.per1_fast);
    sum /= qa;
    sum += net_.per1_simple_b1[bucket];
    return static_cast<int>(sum * net_.per1_scale / (static_cast<int64_t>(qa) * qb));
  }
  const int half = ft / 2;
  const int shift = net_.per2_pair_shift;
  alignas(64) uint8_t act[NnueNet::kPer2MaxFt];
  alignas(32) int32_t l1[kL2];
#if defined(__AVX2__)
  alignas(32) uint16_t nnz[NnueNet::kPer2MaxFt / 4 + 8];
  int count = pairwise_nnz(acc.per1[stm].data(), act, nnz, 0, half, qa, shift);
  count += pairwise_nnz(acc.per1[~stm].data(), act + half, nnz + count, half / 4, half, qa, shift);
  l1_sparse_from_nnz(act, nnz, count, net_.per2_l1w.data() + static_cast<std::size_t>(bucket) * ft * kL2, l1);
#elif defined(__wasm_simd128__)
  alignas(16) uint16_t nnz[NnueNet::kPer2MaxFt / 2 + 8];
  int count = pairwise_nnz(acc.per1[stm].data(), act, nnz, 0, half, qa, shift);
  count += pairwise_nnz(acc.per1[~stm].data(), act + half, nnz + count, half / 2, half, qa, shift);
  l1_sparse_pairs_from_nnz(act, nnz, count, net_.per2_l1w16.data() + static_cast<std::size_t>(bucket) * ft * kL2, l1);
#else
  pairwise(acc.per1[stm].data(), act, half, qa, shift);
  pairwise(acc.per1[~stm].data(), act + half, half, qa, shift);
  l1_sparse(act, ft, net_.per2_l1w.data() + static_cast<std::size_t>(bucket) * ft * kL2, l1);
#endif

  const float dequant = net_.per2_l1_dequant;
  const float* l1b = net_.per2_l1b.data() + bucket * kL2;
  float h2[kL3];
  const float* l2b = net_.per2_l2b.data() + bucket * kL3;
  float skip = 0.0f;
  if (net_.per2_v3) {
    float h1[NnueNet::kPer2L2V3In];
    for (int j = 0; j < 15; ++j) {
      const float x = std::clamp(static_cast<float>(l1[j]) * dequant + l1b[j], 0.0f, 1.0f);
      h1[j] = x * x;
      h1[15 + j] = x;
    }
    skip = static_cast<float>(l1[15]) * dequant + l1b[15];
    const float* l2w = net_.per2_l2w.data() + static_cast<std::size_t>(bucket) * NnueNet::kPer2L2V3In * kL3;
    for (int k = 0; k < kL3; ++k) h2[k] = l2b[k];
    for (int j = 0; j < NnueNet::kPer2L2V3In; ++j)
      for (int k = 0; k < kL3; ++k) h2[k] += l2w[j * kL3 + k] * h1[j];
  } else {
    float h1[kL2];
    for (int j = 0; j < kL2; ++j) {
      const float x = std::clamp(static_cast<float>(l1[j]) * dequant + l1b[j], 0.0f, 1.0f);
      h1[j] = x * x;
    }
    const float* l2w = net_.per2_l2w.data() + static_cast<std::size_t>(bucket) * kL2 * kL3;
    for (int k = 0; k < kL3; ++k) h2[k] = l2b[k];
    for (int j = 0; j < kL2; ++j)
      for (int k = 0; k < kL3; ++k) h2[k] += l2w[j * kL3 + k] * h1[j];
  }
  for (int k = 0; k < kL3; ++k) {
    const float x = std::clamp(h2[k], 0.0f, 1.0f);
    h2[k] = x * x;
  }
  const float* l3w = net_.per2_l3w.data() + bucket * kL3;
  float out = net_.per2_l3b[bucket] + skip;
  for (int k = 0; k < kL3; ++k) out += l3w[k] * h2[k];
  if (net_.per2_has_psqt) {
    out += static_cast<float>(acc.psqt[stm][bucket] - acc.psqt[~stm][bucket]) *
           (1.0f / static_cast<float>(NnueNet::kPer2PsqtScale));
  }
  return static_cast<int>(out * static_cast<float>(net_.per1_scale));
}

// Test hook: the scalar kernels, so tests can check the SIMD ones against them.
namespace per2_detail {
void pairwise_reference(const int16_t* acc, uint8_t* out, int half, int qa, int shift) {
  pairwise_scalar(acc, out, half, qa, shift);
}
void pairwise_fast(const int16_t* acc, uint8_t* out, int half, int qa, int shift) {
  pairwise(acc, out, half, qa, shift);
}
void l1_reference(const uint8_t* in, int n, const int8_t* w, int32_t* out) { l1_sparse_scalar(in, n, w, out); }
void l1_fast(const uint8_t* in, int n, const int8_t* w, int32_t* out) { l1_sparse(in, n, w, out); }
void l1_pairs(const uint8_t* in, int n, const int8_t* w, int32_t* out) {
  const auto w16 = chunks_to_pairs(w, n);
  l1_sparse_pairs(in, n, w16.data(), out);
}
int64_t screlu_reference(const int16_t* acc, const int16_t* w, int n, int qa) {
  return screlu_dot_scalar(acc, w, n, qa);
}
int64_t screlu_fast(const int16_t* acc, const int16_t* w, int n, int qa) { return screlu_dot(acc, w, n, qa, true); }
}  // namespace per2_detail

}  // namespace nsce

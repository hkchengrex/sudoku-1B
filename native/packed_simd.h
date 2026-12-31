// Optional x86 training decoder for the 23-byte format in packed.h.
// Keep the portable path for other CPUs and for codec parity tests.
#pragma once

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SUDOKU_NO_SIMD)
#define SUDOKU_AVX2 1
#include <cpuid.h>
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2,popcnt")))
#define VINLINE static inline AVX2 __attribute__((always_inline))
typedef __m128i Vec;

// The low nine bytes of each vector are one row. The other lanes are padding.
static uint8_t row_prefix[504][16], row_tail[720][16];
static struct { uint8_t second[16], missing[16]; } row_pick[BAND_ROWS];
static uint8_t third_pick[216][16], mask_bits[512][16];
static uint32_t column_order[1296];
static uint64_t column_three[512 * 8];

// Zig's Windows runtime lacks the CPU model used by __builtin_cpu_supports.
// Check the hardware bits and OS support for saving both XMM and YMM state.
static __attribute__((target("xsave"))) int vector_state_enabled(void) {
    return (_xgetbv(0) & 6) == 6;
}

static int init_vectors(void) {
    unsigned a, b, c, d, required = bit_AVX | bit_OSXSAVE | bit_POPCNT;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & required) != required ||
        !__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & bit_AVX2) ||
        !vector_state_enabled()) return 0;
    // Split the first-row permutation rank at 6! to avoid a table of 9! rows.
    for (int i = 0; i < 504; ++i) {
        unsigned left = ALL;
        uint8_t *p = row_prefix[i];
        p[0] = take_digit(&left, i / 56);
        p[1] = take_digit(&left, i / 7 % 8);
        p[2] = take_digit(&left, i % 7);
        memcpy(p + 3, digit_at[left], 6);
    }
    for (int i = 0; i < 720; ++i) {
        unsigned left = ALL & ~7u;
        uint8_t *p = row_tail[i];
        for (int j = 0; j < 3; ++j) p[j] = j;
        int x = i;
        for (int j = 3, fact = 120; j < 9; ++j) {
            p[j] = take_digit(&left, x / fact) - 1;
            x %= fact;
            if (j < 8) fact /= 8 - j;
        }
    }
    for (int i = 0; i < BAND_ROWS; ++i) {
        memcpy(row_pick[i].second, relative_row[i], 9);
        // Indices in the first row of the three missing digits in each box.
        for (int j = 0; j < 9; j += 3) {
            unsigned left = ALL ^ (7u << j);
            for (int k = 0; k < 3; ++k) left ^= 1u << relative_row[i][j + k];
            for (int k = 0; k < 3; ++k) row_pick[i].missing[j + k] = digit_at[left][k] - 1;
        }
    }
    for (int i = 0; i < 216; ++i) {
        int rank = i;
        for (int j = 6; j >= 0; j -= 3, rank /= 6)
            for (int k = 0; k < 3; ++k)
                third_pick[i][j + k] = j + triple[7][rank % 6][k] - 1;
    }
    // Four base-6 digits per word, one byte per column.
    for (int i = 0; i < 1296; ++i) {
        int rank = i;
        for (int j = 3; j >= 0; --j, rank /= 6) column_order[i] |= (rank % 6) << (8 * j);
    }
    for (int i = 0; i <= ALL; ++i) {
        for (int j = 0; j < 9; ++j) mask_bits[i][j] = -(i >> j & 1);
        if (__builtin_popcount(i) != 3) continue;
        for (int j = 0; j < 6; ++j) {
            const uint8_t *d = triple[i][j];
            uint64_t v = 0;
            for (int k = 0; k < 3; ++k) {
                // High half holds the three digits, low half their row masks.
                v |= (uint64_t)d[k] << (32 + 8 * k);
                v |= 1u << (9 * k + d[k] - 1);
            }
            column_three[8 * (ALL ^ i) + j] = v;
        }
    }
    return 1;
}

VINLINE Vec vec(const void *p) {
    return _mm_loadu_si128((const Vec *)p);
}

VINLINE int vector_band(const uint8_t *src, Vec *rows) {
    // Only called at offsets 0 and 5 in a 23-byte record.
    uint64_t rank;
    memcpy(&rank, src, 8);
    rank &= (UINT64_C(1) << 40) - 1;
    if (rank >= UINT64_C(362880) * BAND_ROWS * 216) return 0;
    unsigned first = rank / (BAND_ROWS * 216);
    unsigned second = rank / 216 % BAND_ROWS;
    unsigned third = rank % 216;
    Vec a = _mm_shuffle_epi8(vec(row_prefix[first / 720]), vec(row_tail[first % 720]));
    rows[0] = a;
    rows[1] = _mm_shuffle_epi8(a, vec(row_pick[second].second));
    Vec v = _mm_shuffle_epi8(a, vec(row_pick[second].missing));
    // Sort each triple before applying the stored permutation.
    Vec w = _mm_shuffle_epi8(v, _mm_setr_epi8(1,2,0,4,5,3,7,8,6,0,0,0,0,0,0,0));
    Vec x = _mm_shuffle_epi8(v, _mm_setr_epi8(2,0,1,5,3,4,8,6,7,0,0,0,0,0,0,0));
    Vec lo = _mm_min_epu8(v, w), hi = _mm_max_epu8(v, w);
    Vec low = _mm_min_epu8(lo, x), high = _mm_max_epu8(hi, x);
    Vec mid = _mm_min_epu8(hi, _mm_max_epu8(lo, x));
    Vec sorted = _mm_blendv_epi8(low, mid, _mm_setr_epi8(0,-1,0,0,-1,0,0,-1,0,0,0,0,0,0,0,0));
    sorted = _mm_blendv_epi8(sorted, high, _mm_setr_epi8(0,0,-1,0,0,-1,0,0,-1,0,0,0,0,0,0,0));
    rows[2] = _mm_shuffle_epi8(sorted, vec(third_pick[third]));
    return 1;
}

VINLINE Vec four_triples(const uint64_t *t) {
    Vec a = _mm_setr_epi32(t[0] >> 32, t[1] >> 32, t[2] >> 32, t[3] >> 32);
    return _mm_shuffle_epi8(a, _mm_setr_epi8(0,4,8,12,1,5,9,13,2,6,10,14,0,0,0,0));
}

VINLINE int vector_answer(const uint8_t *src, Vec *rows) {
    if (!vector_band(src, rows) || !vector_band(src + 5, rows + 3)) return 0;
    unsigned bottom = src[10] | (src[11] << 8) | ((src[12] & 31) << 16);
    if (bottom >= 1296u * 1296 || (src[22] & 128)) return 0;
    // Each lane indexes column_three with (used digits << 3) | permutation.
    __m256i seen = _mm256_setzero_si256();
    for (int j = 0; j < 6; ++j) {
        __m256i pos = _mm256_cvtepu8_epi32(rows[j]);
        seen = _mm256_or_si256(seen, _mm256_sllv_epi32(_mm256_set1_epi32(4), pos));
    }
    Vec order = _mm_setr_epi32(column_order[bottom / 1296], column_order[bottom % 1296], 0, 0);
    __m256i offset = _mm256_or_si256(seen, _mm256_cvtepu8_epi32(order));
    uint32_t ids[8];
    _mm256_storeu_si256((__m256i *)ids, offset);
    uint64_t t[8];
    unsigned used = 0;
    for (int j = 0; j < 8; ++j) {
        t[j] = column_three[ids[j]];
        used |= (unsigned)t[j];
    }
    // A valid column contributes one bit to each of three nine-bit row masks.
    // Seeing 24 distinct bits also rejects invalid columns (zero entries).
    if (__builtin_popcount(used) != 24) return 0;
    unsigned missing = (ALL | (ALL << 9) | (ALL << 18)) ^ used;
    Vec left = four_triples(t), right = four_triples(t + 4);
    Vec ab = _mm_unpacklo_epi32(left, right);
    Vec c = _mm_unpackhi_epi32(left, right);
    rows[6] = _mm_insert_epi8(ab, 1 + __builtin_ctz(missing), 8);
    rows[7] = _mm_insert_epi8(_mm_srli_si128(ab, 8), 1 + __builtin_ctz(missing >> 9), 8);
    rows[8] = _mm_insert_epi8(c, 1 + __builtin_ctz(missing >> 18), 8);
    return 1;
}

VINLINE void put_row(uint8_t *p, Vec r, int last) {
    // Overlap stores within a board. The last one must end exactly at byte 81.
    if (!last) {
        _mm_storeu_si128((Vec *)p, r);
    } else {
        _mm_storel_epi64((Vec *)p, r);
        p[8] = _mm_extract_epi8(r, 8);
    }
}

VINLINE Vec givens(const uint8_t *src, int i) {
    unsigned bit = i * 9 + 5;
    const uint8_t *p = src + 12 + bit / 8;
    return vec(mask_bits[((p[0] | (p[1] << 8)) >> (bit % 8)) & ALL]);
}

// Transpose the 8x8 corner with byte, pair and word interleaves.
// Add the ninth row and column separately.
VINLINE void transpose9(Vec *r) {
    Vec a0 = _mm_unpacklo_epi8(r[0], r[1]), a1 = _mm_unpacklo_epi8(r[2], r[3]);
    Vec a2 = _mm_unpacklo_epi8(r[4], r[5]), a3 = _mm_unpacklo_epi8(r[6], r[7]);
    Vec b0 = _mm_unpacklo_epi16(a0, a1), b1 = _mm_unpackhi_epi16(a0, a1);
    Vec b2 = _mm_unpacklo_epi16(a2, a3), b3 = _mm_unpackhi_epi16(a2, a3);
    Vec x[4] = {_mm_unpacklo_epi32(b0, b2), _mm_unpackhi_epi32(b0, b2),
                _mm_unpacklo_epi32(b1, b3), _mm_unpackhi_epi32(b1, b3)};
    Vec y0 = _mm_unpackhi_epi8(r[0], r[1]), y1 = _mm_unpackhi_epi8(r[2], r[3]);
    Vec y2 = _mm_unpackhi_epi8(r[4], r[5]), y3 = _mm_unpackhi_epi8(r[6], r[7]);
    Vec y = _mm_unpacklo_epi32(_mm_unpacklo_epi16(y0, y1), _mm_unpacklo_epi16(y2, y3));
    Vec z = r[8];
    for (int i = 0; i < 4; ++i) {
        r[2 * i] = _mm_unpacklo_epi64(x[i], z);
        r[2 * i + 1] = _mm_unpacklo_epi64(_mm_srli_si128(x[i], 8), _mm_srli_si128(z, 1));
        z = _mm_srli_si128(z, 2);
    }
    r[8] = _mm_unpacklo_epi64(y, z);
}

VINLINE void transform_rows(const uint8_t *src, Vec *r, uint64_t state, uint8_t *p, uint8_t *s) {
    // Carry the mask through the symmetry in bit 7. A byte shuffle uses
    // this bit to zero blank cells, so the answer and puzzle share one grid.
    for (int i = 0; i < 9; ++i) {
        Vec mask = _mm_andnot_si128(givens(src, i), _mm_set1_epi8(-128));
        r[i] = _mm_or_si128(r[i], mask);
    }
    uint8_t rows[16] = {0}, cols[16] = {0}, digits[16] = {0};
    axis_order(rows, &state);
    axis_order(cols, &state);
    if (uniform_index(&state, 2)) transpose9(r);
    permutation(digits + 1, 9, &state);
    for (int i = 1; i <= 9; ++i) ++digits[i];
    Vec perm = vec(digits);
    for (int i = 0; i < 9; ++i) {
        Vec v = _mm_shuffle_epi8(r[rows[i]], vec(cols));
        put_row(p + i * 9, _mm_shuffle_epi8(perm, v), i == 8);
        put_row(s + i * 9, _mm_shuffle_epi8(perm, _mm_and_si128(v, _mm_set1_epi8(15))), i == 8);
    }
}

static AVX2 size_t read_vectors(PackedFiles *boards, const uint8_t *ids, size_t n,
                                uint8_t *p, uint8_t *s, uint64_t seed, int augment) {
    for (size_t i = 0; i < n; ++i, p += CELLS, s += CELLS) {
        uint32_t id;
        memcpy(&id, ids + 4 * i, sizeof(id));
        const uint8_t *src = packed_row(boards, id);
        if (!src) return i;
        Vec rows[9];
        if (!vector_answer(src, rows)) return i;
        if (augment) {
            transform_rows(src, rows, seed ^ id, p, s);
        } else {
            for (int j = 0; j < 9; ++j) {
                put_row(s + 9 * j, rows[j], j == 8);
                put_row(p + 9 * j, _mm_and_si128(rows[j], givens(src, j)), j == 8);
            }
        }
    }
    return n;
}

#undef VINLINE
#undef AVX2
#endif

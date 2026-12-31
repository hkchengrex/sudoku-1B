// Each row holds a solved grid and its original givens in 23 bytes.
#pragma once

#include "engine.h"

enum { BAND_ROWS = 12096, PACKED = 23 };
static uint8_t relative_row[BAND_ROWS][9];
// Select an ordered digit from a nine-bit mask, or all three at once.
static uint8_t digit_at[ALL + 1][9];
static uint8_t triple[ALL + 1][6][3];

static void index_rows(uint8_t *row, int i, unsigned remaining, int *count) {
    if (!remaining) {
        memcpy(relative_row[(*count)++], row, 9);
        return;
    }
    unsigned allowed = remaining & ~(7u << (i / 3 * 3));
    while (allowed) {
        int d = __builtin_ctz(allowed);
        row[i] = d;
        index_rows(row, i + 1, remaining ^ (1u << d), count);
        allowed &= allowed - 1;
    }
}

static int take_digit(unsigned *left, int ordinal) {
    int d = digit_at[*left][ordinal];
    *left ^= 1u << (d - 1);
    return d;
}

static int init_packed_rows(void) {
    uint8_t row[9];
    int count = 0;
    index_rows(row, 0, ALL, &count);
    for (unsigned mask = 1; mask <= ALL; ++mask) {
        int n = 0;
        for (unsigned m = mask; m; m &= m - 1) digit_at[mask][n++] = __builtin_ctz(m) + 1;
        if (n != 3) continue;
        for (int order = 0; order < 6; ++order) {
            unsigned left = mask;
            uint8_t *t = triple[mask][order];
            t[0] = take_digit(&left, order / 2);
            t[1] = take_digit(&left, order % 2);
            t[2] = take_digit(&left, 0);
        }
    }
    return count == BAND_ROWS ? 0 : -1;
}

static void unrank_three(uint8_t *s, int stride, unsigned left, int order) {
    const uint8_t *t = triple[left][order];
    for (int i = 0; i < 3; ++i) s[i * stride] = t[i];
}
static int unrank_band(uint8_t *s, uint64_t rank) {
    if (rank >= UINT64_C(362880) * BAND_ROWS * 216) return 0;
    int third = rank % 216;
    rank /= 216;
    const uint8_t *rel = relative_row[rank % BAND_ROWS];
    unsigned value = rank / BAND_ROWS, left = ALL;
    for (int i = 0, f = 40320; i < 9; ++i) {
        s[i] = take_digit(&left, value / f);
        value %= f;
        if (i < 8) f /= 8 - i;
    }
    for (int i = 0; i < 9; ++i) s[9 + i] = s[rel[i]];
    for (int i = 6; i >= 0; i -= 3) {
        left = ALL;
        for (int j = i; j < i + 3; ++j) left &= ~((1u << (s[j] - 1)) | (1u << (s[9 + j] - 1)));
        unrank_three(s + 18 + i, 1, left, third % 6);
        third /= 6;
    }
    return 1;
}

static int decode_answer(const uint8_t *src, uint8_t *s) {
    for (int j = 0; j < 2; ++j) {
        uint64_t rank = 0;
        for (int k = 4; k >= 0; --k) rank = (rank << 8) | src[5 * j + k];
        if (!unrank_band(s + 27 * j, rank)) return -1;
    }
    unsigned bottom = src[10] | (src[11] << 8) | ((src[12] & 31) << 16);
    if (bottom >= 1679616) return -2;
    for (int j = 7; j >= 0; --j) {
        unsigned left = ALL;
        for (int r = 0; r < 6; ++r) left &= ~(1u << (s[9 * r + j] - 1));
        if (__builtin_popcount(left) != 3) return -3;
        unrank_three(s + 54 + j, 9, left, bottom % 6);
        bottom /= 6;
    }
    for (int r = 54; r < 81; r += 9) {
        unsigned left = ALL;
        for (int j = 0; j < 8; ++j) left &= ~(1u << (s[r + j] - 1));
        if (__builtin_popcount(left) != 1) return -4;
        s[r + 8] = __builtin_ctz(left) + 1;
    }
    // Each top band is valid by construction. We just completed all rows
    // and the first eight columns, so digit counts force column nine too.
    // Each stack now has three copies of every digit, two in its top boxes,
    // leaving exactly one in its bottom box. No solver pass is needed.
    return 0;
}

static int unpack_one(const uint8_t *src, uint8_t *p, uint8_t *s) {
    if ((src[22] & 128) || decode_answer(src, s)) return -1;
    // Each nine-bit clue row fits in two adjacent bytes at any bit offset.
    for (int j = 0; j < CELLS; j += 9) {
        int bit = j + 5;
        const uint8_t *q = src + 12 + bit / 8;
        unsigned mask = (q[0] | (q[1] << 8)) >> (bit % 8);
        for (int k = 0; k < 9; ++k) p[j + k] = s[j + k] & -((mask >> k) & 1u);
    }
    return 0;
}

static void permutation(uint8_t *out, int size, uint64_t *state) {
    for (int i = 0; i < size; ++i) {
        int j = uniform_index(state, i + 1);
        out[i] = i;
        out[i] = out[j];
        out[j] = i;
    }
}

static void axis_order(uint8_t *out, uint64_t *state) {
    uint8_t groups[3];
    permutation(groups, 3, state);
    for (int i = 0; i < 3; ++i) {
        permutation(out + i * 3, 3, state);
        for (int j = 0; j < 3; ++j) out[i * 3 + j] += 3 * groups[i];
    }
}

// Use the row's own stream so scheduling and batch sizes cannot affect its view.
static inline int augmented_pair(const uint8_t *src, uint64_t state, uint8_t *p, uint8_t *s) {
    uint8_t puzzle[81], answer[81], rows[9], cols[9], digits[10] = {0};
    if (unpack_one(src, puzzle, answer)) return -1;
    axis_order(rows, &state);
    axis_order(cols, &state);
    int transpose = uniform_index(&state, 2);
    permutation(digits + 1, 9, &state);
    for (int d = 1; d <= 9; ++d) ++digits[d];
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            int j = transpose ? 9 * cols[c] + rows[r] : 9 * rows[r] + cols[c];
            *p++ = digits[puzzle[j]];
            *s++ = digits[answer[j]];
        }
    }
    return 0;
}

// Encoder and C entry points for the compact offline dataset.
#pragma once

#include "packed.h"

static uint16_t second_index[362880];

static unsigned rank_row(const uint8_t *row) {
    unsigned rank = 0, left = ALL;
    for (int i = 0; i < 9; ++i) {
        unsigned b = 1u << row[i]; // zero based
        rank = rank * (9 - i) + __builtin_popcount(left & (b - 1));
        left ^= b;
    }
    return rank;
}

API int records_init(void) {
    if (init_packed_rows()) return -1;
    for (int i = 0; i < BAND_ROWS; ++i) second_index[rank_row(relative_row[i])] = i;
    return 0;
}

static unsigned rank_three(int a, int b, int c) { return 2 * ((a > b) + (a > c)) + (b > c); }
static uint64_t rank_band(const uint8_t *s) {
    uint8_t inverse[10], row[9], next[9];
    for (int i = 0; i < 9; ++i) {
        inverse[s[i]] = i;
        row[i] = s[i] - 1;
    }
    for (int i = 0; i < 9; ++i) next[i] = inverse[s[9 + i]];
    uint64_t rank = (uint64_t)rank_row(row) * BAND_ROWS + second_index[rank_row(next)];
    for (int j = 18; j < 27; j += 3) rank = 6 * rank + rank_three(s[j], s[j + 1], s[j + 2]);
    return rank;
}

// Two 40-bit ranks and 21 bits for the bottom band. The sampler can
// stage a complete answer in 13 bytes before generating any masks.
static void encode_answer(const uint8_t *s, uint8_t *dst) {
    for (int j = 0; j < 2; ++j) {
        uint64_t rank = rank_band(s + 27 * j);
        for (int k = 0; k < 5; ++k) dst[5 * j + k] = rank >> (8 * k);
    }
    unsigned bottom = 0;
    for (int j = 0; j < 8; ++j) bottom = 6 * bottom + rank_three(s[54 + j], s[63 + j], s[72 + j]);
    for (int j = 0; j < 3; ++j) dst[10 + j] = bottom >> (8 * j);
}

API int encode_answers(const uint8_t *s, int n, uint8_t *dst) {
    for (int i = 0; i < n; ++i, s += CELLS, dst += 13) {
        Board b;
        if (init(&b, s) != 0) return -1;
        encode_answer(s, dst);
    }
    return 0;
}
API int decode_answers(const uint8_t *src, int n, uint8_t *s) {
    for (int i = 0; i < n; ++i, src += 13, s += CELLS)
        if ((src[12] >> 5) || decode_answer(src, s)) return -1;
    return 0;
}

// Follow the 101 solution bits with 81 givens, a singles-only level flag
// and one spare bit. Byte order is little endian.
API int pack(const uint8_t *s, const Candidate *c, int n, uint8_t *dst, uint16_t *total) {
    for (int i = 0; i < n; ++i, s += CELLS, ++c, dst += PACKED) {
        Board b;
        if (init(&b, s) != 0) return -1;
        int blanks = init(&b, c->puzzle);
        if (blanks < 0 || CELLS - blanks != c->clues) return -2;
        unsigned count = 0;
        for (int j = 0; j < blanks; ++j) count += __builtin_popcount(choices(&b, b.empty[j]));
        total[i] = count;
        encode_answer(s, dst);
        __uint128_t tail = dst[12];
        for (int j = 0; j < CELLS; ++j)
            if (c->puzzle[j]) {
                if (c->puzzle[j] != s[j]) return -3;
                tail |= (__uint128_t)1 << (5 + j);
            }
        tail |= (__uint128_t)(c->level == 2) << 86;
        for (int k = 0; k < 11; ++k) dst[12 + k] = tail >> (8 * k);
    }
    return 0;
}

API int unpack(const uint8_t *src, int n, uint8_t *p, uint8_t *s, uint8_t *flags) {
    for (int i = 0; i < n; ++i, src += PACKED, p += CELLS, s += CELLS) {
        if (unpack_one(src, p, s)) return -1;
        flags[i] = src[22] >> 6;
    }
    return 0;
}

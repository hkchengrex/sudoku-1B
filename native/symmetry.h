#pragma once

#include <limits.h>
#include "engine.h"

// Each axis permits 3! ways to order the groups and 3! within each group.
typedef struct { int count; uint8_t order[6 * 6 * 6 * 6][9]; } Orders;

static void enumerate_orders(const unsigned key[9], unsigned used, int n,
                             uint8_t path[9], Orders *out) {
    if (n == 9) {
        memcpy(out->order[out->count++], path, 9);
        return;
    }
    unsigned available = ALL ^ used;
    if (n % 3) available &= 7u << (3 * (path[n - 1] / 3));
    unsigned best = UINT_MAX, ties = 0;
    for (; available; available &= available - 1) {
        int i = __builtin_ctz(available);
        if (key[i] < best) {
            best = key[i];
            ties = 0;
        }
        if (key[i] == best) ties |= 1u << i;
    }
    for (; ties; ties &= ties - 1) {
        path[n] = __builtin_ctz(ties);
        enumerate_orders(key, used | (1u << path[n]), n + 1, path, out);
    }
}

// Rank rows (or columns) by a sorted multiset of invariant labels. Enumerate
// every tie instead of using input order as a tiebreaker.
static void order_lines(uint8_t lines[9][9], Orders *out) {
    uint8_t path[9];
    for (int i = 0; i < 9; ++i) {
        for (int j = 1; j < 9; ++j) {
            int value = lines[i][j];
            int k = j;
            while (k && lines[i][k - 1] > value) {
                lines[i][k] = lines[i][k - 1];
                --k;
            }
            lines[i][k] = value;
        }
    }
    unsigned key[9] = {0}, group[3] = {0};
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) key[i] += memcmp(lines[i], lines[j], 9) > 0;
        group[i / 3] += 1u << (2 * key[i]);  // Base-four histogram of three ranks.
    }
    for (int i = 0; i < 9; ++i) key[i] += 16 * group[i / 3];
    out->count = 0;
    enumerate_orders(key, 0, 0, path, out);
}

// Relabel digits by first occurrence, keeping blanks fixed.
static void consider_order(const Board *b, const uint8_t rows[9], const uint8_t cols[9],
                           int transpose, uint8_t best[CELLS]) {
    uint8_t digits[10] = {0}, cells[CELLS];
    int next = 0, smaller = 0;
    for (int p = 0; p < CELLS; ++p) {
        int r = rows[transpose ? p % 9 : p / 9], c = cols[transpose ? p / 9 : p % 9];
        int d = b->cells[9 * r + c];
        if (d && !digits[d]) digits[d] = ++next;
        cells[p] = digits[d];
        if (!smaller && cells[p] > best[p]) return;
        smaller |= cells[p] < best[p];
    }
    if (smaller) memcpy(best, cells, CELLS);
}

static void canonical(const Board *b, const Orders *rows, const Orders *cols, uint8_t best[CELLS]) {
    memset(best, 255, CELLS);
    for (int r = 0; r < rows->count; ++r) {
        for (int c = 0; c < cols->count; ++c) {
            consider_order(b, rows->order[r], cols->order[c], 0, best);
            consider_order(b, rows->order[r], cols->order[c], 1, best);
        }
    }
}

// Match the digits of two lines. Renaming digits or permuting positions
// preserves the cycle lengths. Reversing the lines inverts the permutation.
static int cycle_score(const Board *b, int axis, int i, const uint8_t pos[10]) {
    int score = 0;
    unsigned left = ALL;
    while (left) {
        int k = __builtin_ctz(left), length = 0;
        do {
            left ^= 1u << k;
            ++length;
            k = pos[b->cells[axis ? 9 * k + i : 9 * i + k]];
        } while (left & (1u << k));
        score += length * length;
    }
    return score;
}

static void positions(const Board *b, int axis, uint8_t pos[9][10]) {
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j) pos[i][b->cells[axis ? 9 * j + i : 9 * i + j]] = j;
}

static uint64_t mix_label(uint64_t value) {
    value *= UINT64_C(0x9e3779b97f4a7c15);
    return value ^ (value >> 32);
}

// Cheap invariant for screening only. Label each line by its two neighbors
// in the same band/stack. Products ignore transposition, sums ignore order.
// A match must still be checked with the exact 81-byte solution key.
static uint64_t solution_signature(const Board *b) {
    uint32_t label[2][9], digit[10] = {0};
    for (int axis = 0; axis < 2; ++axis) {
        uint8_t pos[9][10];
        positions(b, axis, pos);
        for (int g = 0; g < 9; g += 3) {
            for (int v = 0; v < 3; ++v) {
                int i = g + (v + 1) % 3, j = g + (v + 2) % 3;
                label[axis][g + v] = (uint32_t)mix_label(cycle_score(b, axis, i, pos[j]));
            }
        }
    }
    for (int p = 0; p < CELLS; ++p)
        digit[b->cells[p]] += label[0][p / 9] * label[1][p % 9];
    uint64_t tag = 0;
    for (int d = 1; d <= 9; ++d) tag += mix_label(digit[d]);
    return tag;
}

// Ties only cost extra comparisons, since the final key includes all 81 digits.
static void solution_orders(const Board *b, int axis, Orders *out) {
    uint8_t lines[9][9] = {0}, pos[9][10];
    positions(b, axis, pos);
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < i; ++j) {
            int value = i / 3 == j / 3 ? 100 : 0;
            value += cycle_score(b, axis, i, pos[j]);
            lines[i][j] = lines[j][i] = value;
        }
    }
    order_lines(lines, out);
}

static void solution_key(const Board *b, uint8_t out[CELLS]) {
    Orders rows, cols;
    solution_orders(b, 0, &rows);
    solution_orders(b, 1, &cols);
    canonical(b, &rows, &cols, out);
}

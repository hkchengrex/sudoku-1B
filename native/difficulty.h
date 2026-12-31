#pragma once

#include "cover.h"
#include "symmetry.h"

// Keep this layout in sync with _RATING in native.py.
typedef struct {
    int branches;
    uint8_t clues, rounds, solutions;
    int8_t level;
} Rating;
_Static_assert(sizeof(Rating) == 8, "unexpected difficulty record layout");

// Take all naked singles from one snapshot. Only when there are none, take
// all hidden singles. A round is independent of the order cells are visited.
static int force_round(Board *b, int n, int *technique) {
    unsigned masks[CELLS];
    int naked = 0;
    for (int i = 0; i < n; ++i) {
        unsigned m = masks[i] = choices(b, b->empty[i]);
        if (!m) return -1;
        if (!(m & (m - 1))) naked = 1;
    }
    if (!naked) {
        unsigned seen[27] = {0}, repeated[27] = {0};
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) {
                int u = unit(b->empty[i], k);
                repeated[u] |= seen[u] & masks[i];
                seen[u] |= masks[i];
            }
        }
        for (int u = 0; u < 27; ++u)
            if ((seen[u] | b->used[u]) != ALL) return -1;
        for (int i = 0; i < n; ++i) {
            unsigned common = ALL;
            for (int k = 0; k < 3; ++k) common &= repeated[unit(b->empty[i], k)];
            masks[i] &= ~common;
            if (masks[i] & (masks[i] - 1)) return -1;
        }
        *technique = 2;
    }
    int left = 0;
    for (int i = 0; i < n; ++i) {
        int p = b->empty[i];
        unsigned bit = masks[i];
        if (!bit || (bit & (bit - 1))) {
            b->empty[left++] = p;
        } else {
            if (!(choices(b, p) & bit)) return -1;
            toggle(b, p, bit);
            b->cells[p] = __builtin_ctz(bit) + 1;
        }
    }
    return left;
}

// Algorithm X breaks ties by constraint index. Normalize the stalled grid
// using digit frequencies, candidate counts and perpendicular occupancy.
static void puzzle_orders(const Board *b, int axis, const int freq[10], Orders *out) {
    uint8_t lines[9][9];
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) {
            int p = axis ? 9 * j + i : 9 * i + j;
            int d = b->cells[p];
            int label = d ? 10 + freq[d] : __builtin_popcount(choices(b, p));
            lines[i][j] = 10 * label + __builtin_popcount(b->used[unit(p, 1 - axis)]);
        }
    }
    order_lines(lines, out);
}

static int rate_search(const Table *table, Board *b, int n, int *branches) {
    int freq[10] = {0};
    for (int p = 0; p < CELLS; ++p) ++freq[b->cells[p]];
    Orders rows, cols;
    puzzle_orders(b, 0, freq, &rows);
    puzzle_orders(b, 1, freq, &cols);
    // Sparse ambiguous boards (especially the empty grid) can tie in every
    // position. Check eligibility before doing a large normalization.
    if (rows.count * cols.count > 256) {
        int count = search(b, n, 2);
        if (count != 1) return count;
    }
    uint8_t best[CELLS];
    canonical(b, &rows, &cols, best);
    // Sample five constraint orders on this same canonical board. Start in
    // each corner box and the center, alternating row and column traversal.
    // The median limits the effect of a particularly lucky or unlucky tie.
    static const int start[5][2] = {{0, 0}, {0, 6}, {6, 6}, {6, 0}, {3, 3}};
    int work[5];
    for (int i = 0; i < 5; ++i) {
        uint8_t view[CELLS];
        for (int p = 0; p < CELLS; ++p) {
            int r = (start[i][0] + (i % 2 ? p % 9 : p / 9)) % 9;
            int c = (start[i][1] + (i % 2 ? p / 9 : p % 9)) % 9;
            view[p] = best[9 * r + c];
        }
        init(b, view);
        int points = 0;
        int count = cover_solve(table, b, n, 2, NULL, &points);
        if (count != 1) return count;
        int j = i;
        while (j && work[j - 1] > points) {
            work[j] = work[j - 1];
            --j;
        }
        work[j] = points;
        if (i == 2 && work[0] == work[2]) break;  // Already a majority.
    }
    *branches = work[2];
    return 1;
}

static Rating analyze_board(const Table *table, const uint8_t *cells) {
    Board b;
    int n = init(&b, cells);
    Rating result = {.level = -1};
    if (n < 0) {
        for (int p = 0; p < CELLS; ++p) result.clues += cells[p] != 0;
        return result;
    }
    result.clues = CELLS - n;
    int technique = n ? 1 : 0, rounds = 0, branches = 0;
    while (n) {
        int left = force_round(&b, n, &technique);
        if (left < 0) return result;
        if (left == n) break;
        n = left;
        ++rounds;
    }
    result.solutions = n ? rate_search(table, &b, n, &branches) : 1;
    if (result.solutions == 1) {
        result.rounds = rounds;
        result.branches = branches;
        result.level = branches ? 3 : technique;
        for (; branches >= 4; branches /= 4) ++result.level;
    }
    return result;
}

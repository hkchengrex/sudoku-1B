#pragma once

// Each bit names a set of cells whose digits can be exchanged to obtain a
// second completion. At least one of them must stay given. Tracking a subset
// is enough for screening: masks that pass still go through the exact solver.
typedef struct {
    uint64_t at[CELLS], all;
    uint8_t size[64];
} Trades;

static void remember_trade(Trades *t, const uint8_t *cells, int n) {
    if (n > 10 || t->all == UINT64_MAX) return;
    uint64_t bit = t->all + 1;
    t->size[__builtin_ctzll(bit)] = n;
    t->all |= bit;
    for (int i = 0; i < n; ++i) t->at[cells[i]] |= bit;
}

// Return the number of swappable rectangles for the sampling audit.
static int find_trades(Trades *t, const uint8_t *s, int digit_pairs) {
    uint8_t pos[18][10], cells[18];
    int rectangles = 0;
    for (int p = 0; p < CELLS; ++p) {
        pos[p / 9][s[p]] = p;
        pos[9 + p % 9][s[p]] = p;
    }

    // Swapping a cycle between rows in one band (or columns in one
    // stack) preserves both lines and every box. This includes rectangles.
    for (int i = 0; i < 18; ++i) {
        for (int j = i / 3 * 3; j < i; ++j) {
            unsigned left = ALL;
            while (left) {
                int d = __builtin_ctz(left) + 1, n = 0;
                do {
                    left ^= 1u << (d - 1);
                    int p = pos[i][d];
                    int q = i < 9 ? 9 * j + p % 9 : 9 * (p / 9) + j - 9;
                    cells[n++] = p;
                    cells[n++] = q;
                    d = s[q];
                } while (left & (1u << (d - 1)));
                if (n == 4) ++rectangles;
                remember_trade(t, cells, n);
            }
        }
    }

    // A cycle alternating two digits preserves all rows and columns.
    // Each box contains each digit once, so even parity means both or neither.
    if (!digit_pairs) return rectangles;
    for (int d = 1; d <= 9; ++d) {
        for (int e = 1; e < d; ++e) {
            unsigned left = ALL;
            while (left) {
                int r = __builtin_ctz(left), n = 0;
                unsigned odd = 0;
                do {
                    left ^= 1u << r;
                    int p = pos[r][d], q = pos[r][e];
                    cells[n++] = p;
                    cells[n++] = q;
                    odd ^= (1u << unit(p, 2)) ^ (1u << unit(q, 2));
                    r = pos[9 + q % 9][d] / 9;
                } while (left & (1u << r));
                if (!odd && n > 4) remember_trade(t, cells, n);
            }
        }
    }
    return rectangles;
}

// When only one clue still covers a trade, all later removals must keep it.
static uint64_t last_clues(uint8_t *remaining, uint64_t touched) {
    uint64_t locked = 0;
    while (touched) {
        int i = __builtin_ctzll(touched);
        if (--remaining[i] == 1) locked |= UINT64_C(1) << i;
        touched &= touched - 1;
    }
    return locked;
}

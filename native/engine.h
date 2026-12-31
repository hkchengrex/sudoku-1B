#pragma once

#include <stdint.h>
#include <string.h>

enum { CELLS = 81, ALL = 0x1ff };

typedef struct {
    uint16_t used[27];
    uint16_t excluded[CELLS];  // Digit ruled out when testing a clue removal.
    uint8_t cells[CELLS], empty[CELLS];
} Board;

// Row, column and box occupy disjoint ranges in used[].
#define CELL(r, c) {r, 9 + c, 18 + (r / 3) * 3 + c / 3}
#define ROW(r) CELL(r, 0), CELL(r, 1), CELL(r, 2), CELL(r, 3), CELL(r, 4), \
               CELL(r, 5), CELL(r, 6), CELL(r, 7), CELL(r, 8)
static const uint8_t units[CELLS][3] = {
    ROW(0), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7), ROW(8)
};
#undef ROW
#undef CELL

static int unit(int p, int kind) {
    return units[p][kind];
}

static unsigned choices(const Board *b, int p) {
    return ALL & ~(b->excluded[p] | b->used[unit(p, 0)] | b->used[unit(p, 1)] | b->used[unit(p, 2)]);
}

// A move and its undo toggle the same three bits.
static void toggle(Board *b, int p, unsigned bit) {
    for (int k = 0; k < 3; ++k) b->used[unit(p, k)] ^= bit;
}

static int init(Board *b, const uint8_t *cells) {
    int n = 0;
    *b = (Board){0};
    memcpy(b->cells, cells, CELLS);
    for (int p = 0; p < CELLS; ++p) {
        unsigned d = b->cells[p];
        if (d == 0) {
            b->empty[n++] = p;
        } else {
            if (d > 9 || !(choices(b, p) & (1u << (d - 1)))) return -1;
            toggle(b, p, 1u << (d - 1));
        }
    }
    return n;
}

static uint64_t random_word(uint64_t *seed) {
    uint64_t z = (*seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    z ^= z >> 31;
    return z >> 32;
}

// Rejection removes rounding bias when mapping a 32-bit draw to a mask index.
static unsigned uniform_index(uint64_t *seed, unsigned bound) {
    uint64_t product = random_word(seed) * bound;
    if ((uint32_t)product < bound) {
        unsigned threshold = -bound % bound;
        while ((uint32_t)product < threshold) product = random_word(seed) * bound;
    }
    return product >> 32;
}

static int search(Board *b, int n, int limit);

static int try_digits(Board *b, int n, int p, unsigned mask, int limit) {
    int found = 0;
    while (mask && found < limit) {
        unsigned bits = mask;
        unsigned bit = bits & -bits;
        mask ^= bit;
        toggle(b, p, bit);
        found += search(b, n, limit - found);
        toggle(b, p, bit);
    }
    return found;
}

// Uniqueness checks need no answer grid. Keep just the occupied digits and
// compact the list of open cells as a whole pass of singles is applied.
// Return the number still open, or -1 on a contradiction.
static int propagate(Board *b, int n) {
    for (;;) {
        int kept = 0;
        // Low bits record digits seen once or more, high bits twice or more.
        uint32_t seen[27] = {0};
        for (int i = 0; i < n; ++i) {
            int p = b->empty[i];
            unsigned mask = choices(b, p);
            if (!mask) return -1;
            if (!(mask & (mask - 1))) {
                toggle(b, p, mask);
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                int u = unit(p, k);
                seen[u] |= mask | ((seen[u] & mask) << 16);
            }
            b->empty[kept++] = p;
        }
        if (!kept) return 0;
        // Newly placed singles can only shrink earlier candidate sets.
        // Discard satisfied digits and recheck each placement below.
        unsigned forced = 0;
        for (int u = 0; u < 27; ++u) {
            unsigned missing = ALL ^ b->used[u];
            if (missing & ~seen[u]) return -1;
            seen[u] &= missing & ~(seen[u] >> 16);
            forced |= seen[u];
        }
        if (forced) {
            int remain = 0;
            for (int i = 0; i < kept; ++i) {
                int p = b->empty[i];
                unsigned bit = seen[unit(p, 0)] | seen[unit(p, 1)] | seen[unit(p, 2)];
                bit &= choices(b, p);
                if (bit) {
                    if (bit & (bit - 1)) return -1;
                    toggle(b, p, bit);
                } else {
                    b->empty[remain++] = p;
                }
            }
            if (!remain) return 0;
            kept = remain;
        }
        if (kept == n) return n;
        n = kept;
    }
}

// Only empty[0..n) is active. Its order can change during backtracking.
static int search(Board *b, int n, int limit) {
    Board copy = *b;
    b = &copy;
    n = propagate(b, n);
    if (n <= 0) return n == 0;
    int best = 10, index = 0;
    unsigned mask = 0;
    for (int i = 0; i < n; ++i) {
        unsigned options = choices(b, b->empty[i]);
        int count = __builtin_popcount(options);
        if (count < best) {
            best = count;
            mask = options;
            index = i;
            if (best <= 2) break;
        }
    }
    if (!mask) return 0;
    int p = b->empty[index];
    b->empty[index] = b->empty[n - 1];
    b->empty[n - 1] = p;
    return try_digits(b, n - 1, p, mask, limit);
}

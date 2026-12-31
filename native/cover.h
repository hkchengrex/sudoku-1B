#pragma once

#include <limits.h>
#include "engine.h"

// Algorithm X. Each of 729 placements covers four of the
// 324 constraints. Each constraint has at most nine live placements.
typedef struct { uint16_t col[4], bit[4]; } Placement;
typedef struct { Placement move[729]; uint16_t row[324][9]; } Table;
typedef struct {
    uint16_t live[324], forced[324];
    int pending;
    uint8_t answer[81];
} Cover;

static void build_table(Table *t) {
    for (int i = 0; i < 729; ++i) {
        int p = i / 9, d = i % 9, r = p / 9, c = p % 9;
        int index[] = {d, c, r, r % 3 * 3 + c % 3};
        for (int j = 0; j < 4; ++j) {
            int col = j ? 81 + 9 * unit(p, j - 1) + d : p;
            t->move[i].col[j] = col;
            t->move[i].bit[j] = 1u << index[j];
            t->row[col][index[j]] = i;
        }
    }
}

static int select_row(const Table *t, Cover *s, int row) {
    const Placement *m = &t->move[row];
    s->answer[row / 9] = row % 9 + 1;
    for (int j = 0; j < 4; ++j) {
        int col = m->col[j];
        unsigned other = s->live[col] & ~m->bit[j];
        s->live[col] = 0;
        while (other) {
            const Placement *conflict = &t->move[t->row[col][__builtin_ctz(other)]];
            other &= other - 1;
            for (int k = 0; k < 4; ++k) {
                if (k == j) continue;
                uint16_t *slot = &s->live[conflict->col[k]];
                *slot &= ~conflict->bit[k];
                if (!*slot) return 0;
                // A constraint can shrink to a single placement only once.
                if (!(*slot & (*slot - 1))) s->forced[s->pending++] = conflict->col[k];
            }
        }
    }
    return 1;
}

static int exact(const Table *t, Cover *s, int n, int limit, uint8_t *out, int *branches) {
    while (n) {
        // A move can satisfy several pending constraints at once.
        while (s->pending && !s->live[s->forced[s->pending - 1]]) --s->pending;
        if (s->pending) {
            int col = s->forced[--s->pending];
            if (!select_row(t, s, t->row[col][__builtin_ctz(s->live[col])])) return 0;
            --n;
            continue;
        }
        int col = -1, best = 10;
        for (int j = 0; j < 324; ++j) {
            if (!s->live[j]) continue;
            int size = __builtin_popcount(s->live[j]);
            if (size < best) {
                col = j;
                best = size;
                if (best == 2) break;
            }
        }
        if (col < 0) return 0;
        unsigned mask = s->live[col];
        --n;
        if (*branches < INT_MAX) ++*branches;
        int found = 0;
        while (mask && found < limit) {
            Cover child = *s;
            if (select_row(t, &child, t->row[col][__builtin_ctz(mask)]))
                found += exact(t, &child, n, limit - found, out, branches);
            mask &= mask - 1;
        }
        return found;
    }
    if (out) memcpy(out, s->answer, CELLS);
    return 1;
}

static int cover_solve(const Table *t, Board *b, int n, int limit, uint8_t *out, int *branches) {
    Cover s = {0};
    memcpy(s.answer, b->cells, CELLS);
    for (int i = 0; i < n; ++i) {
        int p = b->empty[i];
        for (unsigned mask = choices(b, p); mask; mask &= mask - 1) {
            const Placement *m = &t->move[p * 9 + __builtin_ctz(mask)];
            for (int j = 0; j < 4; ++j) s.live[m->col[j]] |= m->bit[j];
        }
    }
    for (int j = 0; j < 324; ++j)
        if (__builtin_popcount(s.live[j]) == 1) s.forced[s.pending++] = j;
    return exact(t, &s, n, limit, out, branches);
}

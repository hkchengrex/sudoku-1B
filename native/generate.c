// Try 16 independent deletion orders per solution and keep the shortlist.
#include "difficulty.h"
#include "trades.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum { DRAWS = 16, SHORTLIST = 3 };
typedef struct {
    uint8_t puzzle[CELLS], level, clues, rounds;
    int32_t branches;
} Candidate;
_Static_assert(sizeof(Candidate) == 88, "candidate layout");

typedef __uint128_t CellSet;
#include "boxes.h"

static Rating minimal(const Table *table, const Board *full, const Boxes *solved,
                      const Trades *trades, uint64_t seed, uint8_t *out, const CellSet *scope) {
    CellSet empty = 0, free_units[10][3] = {{0}};
    Board b = *full;
    Boxes grid = *solved;
    uint8_t order[CELLS], remaining[64];
    for (int i = 0; i < CELLS; ++i) {
        int j = uniform_index(&seed, i + 1);
        if (i != j) order[i] = order[j];
        order[j] = i;
    }
    uint64_t locked = 0;
    memcpy(remaining, trades->size, sizeof(remaining));
    int n = 0;
    for (int i = 0; i < CELLS; ++i) {
        int p = order[i];
        uint64_t hits = trades->at[p];
        if (hits & locked) continue;
        // If the original digit has nowhere else to go in even one
        // of its three units, every completion restores this clue.
        // Otherwise forbid it at p and test the alternatives exactly.
        int d = b.cells[p];
        CellSet row = scope[unit(p, 0)], col = scope[unit(p, 1)], box = scope[unit(p, 2)];
        CellSet next_row = free_units[d][0] | row, next_col = free_units[d][1] | col;
        CellSet next_box = free_units[d][2] | box;
        CellSet possible = empty & next_row & next_col & next_box;
        unsigned original = 1u << (d - 1);
        if ((possible & row) && (possible & col) && (possible & box) && choices(&b, p)) {
            Boxes trial = grid;
            trial.m[box_slot(p)][box_index(p)] = ALL ^ original;
            if (solvable(&trial)) continue;
        }
        toggle(&b, p, original);
        b.cells[p] = 0;
        free_units[d][0] = next_row;
        free_units[d][1] = next_col;
        free_units[d][2] = next_box;
        grid.m[box_slot(p)][box_index(p)] = ALL;
        empty |= (CellSet)1 << p;
        ++n;
        locked |= last_clues(remaining, hits);
    }
    memcpy(out, b.cells, CELLS);
    return rate_mask(table, &grid, n);
}

API int shortlist(const uint8_t *s, const uint64_t *seeds, int n, Candidate *out) {
    Table table;
    build_table(&table);
    CellSet scope[27] = {0};
    for (int p = 0; p < 81; ++p)
        for (int i = 0; i < 3; ++i) scope[unit(p, i)] |= (CellSet)1 << p;
    for (int i = 0; i < n; ++i, s += CELLS, seeds += DRAWS, out += SHORTLIST) {
        Board full;
        if (init(&full, s) != 0) return -1;
        Boxes solved = {0};
        for (int p = 0; p < 81; ++p) solved.m[box_slot(p)][box_index(p)] = 1u << (s[p] - 1);
        Trades trades = {0};
        find_trades(&trades, s, 1);
        out[1].branches = out[2].branches = -1;
        for (int j = 0; j < DRAWS; ++j) {
            Candidate c;
            Rating r = minimal(&table, &full, &solved, &trades, seeds[j], c.puzzle, scope);
            if (r.solutions != 1) return -2;
            c.level = r.level;
            c.clues = r.clues;
            c.rounds = r.rounds;
            c.branches = r.branches;
            if (!j) out[0] = c;
            if (c.branches > out[1].branches) {
                if (j) out[2] = out[1];
                out[1] = c;
            } else if (c.branches > out[2].branches)
                out[2] = c;
        }
    }
    return 0;
}

#include "records.h"

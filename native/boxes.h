#pragma once

// Each 16-bit lane represents one box. m[k] contains the candidates for
// local position k across all nine boxes. Unused lanes never participate in
// the permutations or the final test. Both GCC and Clang support this type.
typedef uint16_t Lane __attribute__((vector_size(32)));
typedef struct {
    Lane m[9];
} Boxes;
static inline int box_index(int p) { return p / 27 * 3 + p % 9 / 3; }
static inline int box_slot(int p) { return p / 9 % 3 * 3 + p % 3; }
static inline int any_mask(Lane v) {
    typedef uint64_t Wide __attribute__((vector_size(32)));
    Wide w = (Wide)v;
    return (w[0] | w[1] | (w[2] & 65535)) != 0;
}

// Each lane sees its two neighboring boxes in the same band or stack.
#define H1(a) __builtin_shufflevector(a, a, 1, 2, 0, 4, 5, 3, 7, 8, 6, 9, 10, 11, 12, 13, 14, 15)
#define H2(a) __builtin_shufflevector(a, a, 2, 0, 1, 5, 3, 4, 8, 6, 7, 9, 10, 11, 12, 13, 14, 15)
#define V1(a) __builtin_shufflevector(a, a, 3, 4, 5, 6, 7, 8, 0, 1, 2, 9, 10, 11, 12, 13, 14, 15)
#define V2(a) __builtin_shufflevector(a, a, 6, 7, 8, 0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15)

// A digit must occupy each of the three local rows exactly once across
// the band. The digit can stay in x iff the neighboring boxes can use y
// and z in either order. Repeat with columns across a stack.
static inline __attribute__((always_inline)) Lane match(Lane *x, Lane *y, Lane *z, int vertical) {
    Lane a = *x, b = *y, c = *z;
    Lane a1 = vertical ? V1(a) : H1(a), a2 = vertical ? V2(a) : H2(a);
    Lane b1 = vertical ? V1(b) : H1(b), b2 = vertical ? V2(b) : H2(b);
    Lane c1 = vertical ? V1(c) : H1(c), c2 = vertical ? V2(c) : H2(c);
    *x = a & ((b1 & c2) | (b2 & c1));
    *y = b & ((a1 & c2) | (a2 & c1));
    *z = c & ((a1 & b2) | (a2 & b1));
    return *x | *y | *z;
}

// Repeatedly force singles and restrict the row and column permutations.
// Return 0 on contradiction, 1 if a branch is needed and 2 on completion.
static inline __attribute__((always_inline)) int settle(Boxes *state) {
    for (;;) {
        Lane forced[9], options[9], single = {0};
        Lane seen[3], two[3];
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            Lane a = state->m[3 * u], b = state->m[3 * u + 1], c = state->m[3 * u + 2];
            two[u] = (a & b) | ((a | b) & c);
            seen[u] = a | b | c;
        }
        Lane twice =
            two[0] | two[1] | two[2] | (seen[0] & seen[1]) | ((seen[0] | seen[1]) & seen[2]);
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            Lane m = state->m[k], only = m & ~twice;
            forced[k] = m & ((m & (m - 1)) == 0);
            forced[k] |= only & ((only & (only - 1)) == 0);
            single |= forced[k];
        }
#pragma unroll
        for (int k = 0; k < 9; ++k)
            options[k] = (state->m[k] & ~single & (forced[k] == 0)) | forced[k];
        Lane row0 = options[0] | options[1] | options[2];
        Lane row1 = options[3] | options[4] | options[5];
        Lane row2 = options[6] | options[7] | options[8];
        Lane col0 = options[0] | options[3] | options[6];
        Lane col1 = options[1] | options[4] | options[7];
        Lane col2 = options[2] | options[5] | options[8];
        Lane rows = match(&row0, &row1, &row2, 0);
        Lane cols = match(&col0, &col1, &col2, 1);
        Lane invalid = (rows & cols) ^ ALL;
        Lane row[3] = {row0, row1, row2}, col[3] = {col0, col1, col2}, change = {0};
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            Lane m = options[k] & row[k / 3] & col[k % 3];
            invalid |= (m == 0);
            change |= state->m[k] ^ m;
            state->m[k] = m;
        }
        if (any_mask(invalid)) return 0;
        if (!any_mask(single ^ ALL)) return 2;
        if (!any_mask(change)) return 1;
    }
}
static int solvable(Boxes *state) {
    int status = settle(state);
    if (status != 1) return status == 2;
    int best = 10, i = -1, j = -1;
    unsigned mask = 0;
    for (int r = 0; r < 9; ++r)
        for (int b = 0; b < 9; ++b) {
            unsigned m = state->m[r][b];
            int n = __builtin_popcount(m);
            if (n > 1 && n < best) {
                i = r;
                j = b;
                best = n;
                mask = m;
                if (n == 2) goto branch;
            }
        }
    if (i < 0) return 1;
branch:
    for (; mask; mask &= mask - 1) {
        Boxes tmp = *state;
        tmp.m[i][j] = mask & -mask;
        if (solvable(&tmp)) return 1;
    }
    return 0;
}

// Scoring takes a snapshot of all naked singles, using a wave of hidden
// singles only if the first list is empty. Nothing stronger belongs here.
static inline __attribute__((always_inline)) Lane repeated(Lane a, Lane b, Lane c) {
    return (a & b) | ((a | b) & c);
}
static inline __attribute__((always_inline)) Lane row_union(Lane *v, int i) {
    return v[3 * i] | v[3 * i + 1] | v[3 * i + 2];
}
static inline __attribute__((always_inline)) Lane col_union(Lane *v, int i) {
    return v[i] | v[i + 3] | v[i + 6];
}
static Rating rate_mask(const Table *table, const Boxes *initial, int blanks) {
    Rating result = {.clues = 81 - blanks, .solutions = 1, .level = 1};
    Lane filled[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) filled[i] = initial->m[i] & (initial->m[i] != ALL);
    for (;;) {
        Lane used_r[3], used_c[3], box = {0};
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            Lane row = row_union(filled, i), col = col_union(filled, i);
            box |= row;
            used_r[i] = row | H1(row) | H2(row);
            used_c[i] = col | V1(col) | V2(col);
        }
        if (!any_mask(box ^ ALL)) return result;
        Lane masks[9], moves[9], any = {0};
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            Lane m = (ALL & ~(box | used_r[k / 3] | used_c[k % 3])) & (filled[k] == 0);
            masks[k] = m;
            moves[k] = m & ((m & (m - 1)) == 0);
            any |= moves[k];
        }
        if (!any_mask(any)) {
            Lane once[3], twice[3], row_rep[3], col_rep[3];
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                Lane row = once[i] = row_union(masks, i), col = col_union(masks, i);
                twice[i] = repeated(masks[3 * i], masks[3 * i + 1], masks[3 * i + 2]);
                row_rep[i] = twice[i] | H1(row) | H2(row);
                col_rep[i] = repeated(masks[i], masks[i + 3], masks[i + 6]) | V1(col) | V2(col);
            }
            Lane box_rep = twice[0] | twice[1] | twice[2] | repeated(once[0], once[1], once[2]);
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                moves[k] = masks[k] & ~(box_rep & row_rep[k / 3] & col_rep[k % 3]);
                any |= moves[k];
            }
            if (!any_mask(any)) break;
            result.level = 2;
        }
#pragma unroll
        for (int k = 0; k < 9; ++k) filled[k] |= moves[k];
        ++result.rounds;
    }
    uint8_t stalled[81];
    for (int p = 0; p < 81; ++p) {
        unsigned m = filled[box_slot(p)][box_index(p)];
        stalled[p] = m ? __builtin_ctz(m) + 1 : 0;
    }
    Board board;
    int n = init(&board, stalled);
    if (n < 1) {
        result.solutions = 0;
        return result;
    }
    result.solutions = rate_search(table, &board, n, &result.branches);
    result.level = 3;
    for (int k = result.branches; k >= 4; k /= 4) ++result.level;
    return result;
}

#undef H1
#undef H2
#undef V1
#undef V2

// Sparse reader for Raaphorst's Sudoku class catalog.
// Format: https://github.com/sraaphorst/sudoku-generation/blob/main/docs/FORMAT.md
// IDs are local to a band file, zero based, sorted and distinct.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum { ALL = 511, ROWS = 40320 }; // Row 4 begins with 2.
#define EACH(x, m) for (unsigned x = (m); x; x &= x - 1)
static inline int digit(unsigned m) { return __builtin_ctz(m) + 1; }
static inline int bit(int d) { return 1 << (d - 1); }

typedef struct {
    uint8_t d[3];
    uint16_t mask;
} Triple;

typedef struct {
    int n;
    Triple option[216]; // at most 6 possibilities in each column
} Choices;

typedef struct {
    Triple row[3];
    uint32_t end;
} Prefix;

typedef struct {
    Choices stacks[3][512];
    int n;
    Prefix rows[ROWS];
} Middle;

static void build_triples(Middle *m, const uint8_t *top) {
    for (int s = 0; s < 3; ++s) {
        int ok[3] = {ALL, ALL, ALL};
        for (int i = 0; i < 9; ++i) ok[i % 3] &= ~bit(top[9 * (i / 3) + 3 * s + i % 3]);
        for (int avail = 0; avail <= ALL; ++avail) {
            Choices *set = &m->stacks[s][avail];
            set->n = 0;
            EACH (i, avail & ok[0]) {
                int a = digit(i), rest = avail ^ bit(a);
                EACH (j, rest & ok[1]) {
                    int b = digit(j);
                    EACH (k, (rest ^ bit(b)) & ok[2]) {
                        int c = digit(k);
                        Triple t = {{a, b, c}, bit(a) | bit(b) | bit(c)};
                        set->option[set->n++] = t;
                    }
                }
            }
        }
    }
}

// Once the first two triples of row 5 are fixed, the digits for each
// remaining triple are determined, but their order is free. Count those
// orders together. For decoding, index the product in lexicographic order.
static uint32_t lower_rows(const Middle *m, const Triple *row, uint32_t rank, uint8_t *out) {
    const Choices *left = &m->stacks[0][ALL ^ row[0].mask];
    uint32_t total = 0;
    for (int i = 0; i < left->n; ++i) {
        const Triple *a = &left->option[i];
        const Choices *lo = &m->stacks[0][ALL ^ row[0].mask ^ a->mask];
        int skip = 0;
        while (skip < lo->n && lo->option[skip].d[0] < a->d[0]) ++skip;
        int n = lo->n - skip;
        if (!n) continue;
        const Choices *center = &m->stacks[1][ALL & ~(row[1].mask | a->mask)];
        for (int j = 0; j < center->n; ++j) {
            const Triple *b = &center->option[j];
            int last = ALL ^ a->mask ^ b->mask;
            if (last & row[2].mask) continue;
            const Choices *right = &m->stacks[2][last];
            const Choices *mid = &m->stacks[1][ALL ^ row[1].mask ^ b->mask];
            const Choices *hi = &m->stacks[2][ALL ^ row[2].mask ^ last];
            uint32_t ways = right->n * n * mid->n * hi->n;
            if (out && rank < total + ways) {
                rank -= total;
                memcpy(out, a->d, 3);
                memcpy(out + 3, b->d, 3);
                memcpy(out + 15, hi->option[rank % hi->n].d, 3);
                rank /= hi->n;
                memcpy(out + 12, mid->option[rank % mid->n].d, 3);
                rank /= mid->n;
                memcpy(out + 9, lo->option[skip + rank % n].d, 3);
                memcpy(out + 6, right->option[rank / n].d, 3);
                return 1;
            }
            total += ways;
        }
    }
    return out ? 0 : total;
}

static int index_middle(Middle *m, const uint8_t *top) {
    build_triples(m, top);
    uint32_t end = 0;
    m->n = 0;
    const Choices *s = &m->stacks[0][ALL];
    for (int i = 0; i < s->n; ++i) {
        Triple a = s->option[i];
        if (a.d[0] != 2) continue;
        const Choices *t = &m->stacks[1][ALL ^ a.mask];
        for (int j = 0; j < t->n; ++j) {
            Triple b = t->option[j];
            const Choices *u = &m->stacks[2][ALL ^ a.mask ^ b.mask];
            if (!u->n) continue;
            Triple row[3] = {a, b, u->option[0]};
            uint32_t ways = lower_rows(m, row, 0, NULL);
            if (!ways) continue;
            for (int k = 0; k < u->n; ++k) {
                if (m->n == ROWS || end > UINT32_MAX - ways) return 0;
                end += ways;
                m->rows[m->n++] = (Prefix){{a, b, u->option[k]}, end};
            }
        }
    }
    return m->n > 0;
}

static int decode_middle(const Middle *m, uint32_t rank, uint8_t *out) {
    int lo = 0, hi = m->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (rank < m->rows[mid].end)
            hi = mid;
        else
            lo = mid + 1;
    }
    if (lo == m->n) return 0;
    if (lo) rank -= m->rows[lo - 1].end;
    const Triple *row = m->rows[lo].row;
    for (int i = 0; i < 3; ++i) memcpy(out + 3 * i, row[i].d, 3);
    return lower_rows(m, row, rank, out + 9);
}

// The last three rows have disjoint column triples within each box.
// The first column must be ascending. Row 9 is forced by the first eight.
static int bottom_row(uint8_t *p, int *missing, int i, int used, uint32_t *rank) {
    if (i == 18) {
        if (*rank) {
            --*rank;
            return 0;
        }
        for (int j = 0; j < 9; ++j) p[18 + j] = digit(missing[j]);
        return 1;
    }
    int j = i % 9;
    int options = j ? (missing[j] & ~used) : (missing[0] & -missing[0]);
    EACH (x, options) {
        int d = digit(x);
        p[i] = d;
        missing[j] ^= bit(d);
        if (bottom_row(p, missing, i + 1, (j ? used : 0) | bit(d), rank)) return 1;
        missing[j] ^= bit(d);
    }
    return 0;
}
static int decode_bottom(uint8_t *p, uint32_t rank) {
    int missing[9];
    for (int c = 0; c < 9; ++c) {
        int mask = ALL;
        for (int r = 0; r < 6; ++r) mask &= ~bit(p[r * 9 + c]);
        if (__builtin_popcount(mask) != 3) return 0;
        missing[c] = mask;
    }
    return bottom_row(p + 54, missing, 0, 0, &rank);
}

static uint32_t u32(const uint8_t *p) {
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint64_t u64(const uint8_t *p) { return u32(p) | ((uint64_t)u32(p + 4) << 32); }

static inline uint32_t varint(const uint8_t **p, const uint8_t *end) {
    uint32_t value = 0;
    for (int shift = 0; shift < 32 && *p < end; shift += 7) {
        unsigned x = *(*p)++;
        if (shift == 28 && x > 15) return UINT32_MAX;
        value |= (x & 127) << shift;
        if (x < 128) return value;
    }
    return UINT32_MAX;
}

static int extract(Middle *m, const uint8_t *data, size_t size, const uint64_t *ids, int n,
                   uint8_t *out) {
    if (size < 64 || memcmp(data, "SUDCAT1\n", 8)) return -1;
    uint32_t blocks = u32(data + 12);
    uint64_t count = u64(data + 16);
    if (!blocks || blocks > (size - 64) / 24 || ids[n - 1] >= count) return -1;
    for (int i = 1; i < n; ++i)
        if (ids[i] <= ids[i - 1]) return -1;
    uint8_t grid[81];
    int col[9] = {0}, box[3] = {0}, row[3] = {0};
    for (int i = 0; i < 27; ++i) {
        int d = data[24 + i] - '0';
        if (d < 1 || d > 9 || ((col[i % 9] | box[i % 9 / 3] | row[i / 9]) & bit(d))) return -2;
        grid[i] = d;
        col[i % 9] |= bit(d);
        box[i % 9 / 3] |= bit(d);
        row[i / 9] |= bit(d);
    }
    if (!index_middle(m, grid)) return -2;
    int done = 0;
    for (uint32_t k = 0; k < blocks && done < n; ++k) {
        const uint8_t *header = data + 64 + (size_t)k * 24;
        uint64_t id = u64(header + 8), limit = k + 1 < blocks ? u64(header + 32) : count;
        if (ids[done] >= limit) continue;
        uint64_t start = u64(header), end = k + 1 < blocks ? u64(header + 24) : size;
        if (id > ids[done] || start >= end || end > size || limit > count) return -3;
        uint32_t middle = u32(header + 16);
        const uint8_t *p = data + start, *stop = data + end;
        while (done < n && ids[done] < limit) {
            uint32_t gap = varint(&p, stop), length = varint(&p, stop);
            if (gap >= UINT32_MAX - middle || !length || length > limit - id || length > stop - p)
                return -4;
            middle += gap;
            if (ids[done] < id + length && !decode_middle(m, middle, grid + 27)) return -5;
            uint32_t bottom = 0;
            for (uint32_t j = 0; j < length; ++j, ++id) {
                uint32_t delta = varint(&p, stop);
                if (delta >= UINT32_MAX - bottom) return -4;
                bottom += delta;
                if (id == ids[done]) {
                    if (!decode_bottom(grid, bottom)) return -6;
                    memcpy(out + 81 * (size_t)done, grid, 81);
                    if (++done == n) return 0;
                }
                ++bottom;
            }
        }
    }
    return done == n ? 0 : -7;
}

API int catalog_extract(const uint8_t *data, size_t size, const uint64_t *ids, int n,
                        uint8_t *out) {
    if (n <= 0) return -1;
    Middle *m = malloc(sizeof(*m));
    if (!m) return -8;
    int code = extract(m, data, size, ids, n, out);
    free(m);
    return code;
}

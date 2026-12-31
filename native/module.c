#define Py_LIMITED_API 0x030B0000  // Py_buffer is stable starting with CPython 3.11.
#include <Python.h>
#include "difficulty.h"
#include "packed.h"

// Validation uses one flat buffer. Training uses four buffers per shard.
// Logical ID 4*r + g always denotes row r of group g, including after growth.
typedef struct {
    Py_buffer *files;
    size_t count, shard_rows;
    int unmapped;
} PackedFiles;

static inline const uint8_t *packed_row(PackedFiles *src, uint32_t id) {
    size_t slot = 0, row = id;
    if (src->shard_rows) {
        slot = id & 3;
        row = id >> 2;
        if (row >= src->shard_rows) {
            slot += 4 * (row / src->shard_rows);
            if (slot >= src->count) return NULL;
            row %= src->shard_rows;
        }
    }
    const Py_buffer *file = &src->files[slot];
    if (row >= (size_t)file->len / PACKED) {
        src->unmapped = !file->obj;
        return NULL;
    }
    return (const uint8_t *)file->buf + row * PACKED;
}

#include "packed_simd.h"

#ifdef SUDOKU_AVX2
static int use_vectors;
#endif

enum Operation { COUNT, ANALYZE, SOLUTION_KEY, SOLUTION_SIGNATURE };

static PyObject *process(PyObject *self, PyObject *boards, enum Operation op) {
    Py_buffer input;
    if (PyObject_GetBuffer(boards, &input, PyBUF_STRIDES) < 0) return NULL;
    if ((input.ndim != 1 && input.ndim != 2) || input.itemsize != 1 ||
        input.shape[input.ndim - 1] != CELLS || (input.len && input.strides[input.ndim - 1] != 1)) {
        PyBuffer_Release(&input);
        return PyErr_Format(PyExc_ValueError, "Expected complete 81-byte boards");
    }
    Py_ssize_t size = input.len / CELLS;
    Py_ssize_t width = op == ANALYZE ? sizeof(Rating) : op == COUNT ? 1 :
                      op == SOLUTION_SIGNATURE ? sizeof(uint64_t) : CELLS;
    PyObject *result = PyByteArray_FromStringAndSize(NULL, size * width);
    if (!result) {
        PyBuffer_Release(&input);
        return NULL;
    }
    uint8_t *out = (uint8_t *)PyByteArray_AsString(result);
    const uint8_t *src = input.buf;
    const Table *table = PyModule_GetState(self);
    Py_ssize_t i = 0;
    Py_BEGIN_ALLOW_THREADS
    for (; i < size; ++i) {
        // Paired datasets interleave puzzles and answers, with a 162-byte row stride.
        const uint8_t *cells = src + i * input.strides[0];
        if (op == ANALYZE) {
            Rating rating = analyze_board(table, cells);
            memcpy(out + i * width, &rating, sizeof(rating));
            continue;
        }
        Board board;
        int n = init(&board, cells);
        if (op == SOLUTION_KEY || op == SOLUTION_SIGNATURE) {
            if (n != 0) break;
            if (op == SOLUTION_KEY) {
                solution_key(&board, out + i * width);
            } else {
                uint64_t tag = solution_signature(&board);
                memcpy(out + i * width, &tag, width);
            }
        } else if (op == COUNT) {
            out[i] = n < 0 ? 0 : search(&board, n, 2);
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&input);
    if (i != size) {
        Py_DECREF(result);
        return PyErr_Format(PyExc_ValueError, "Invalid completed grid at index %zd", i);
    }
    return result;
}

static PyObject *count_solutions(PyObject *self, PyObject *boards) {
    return process(self, boards, COUNT);
}

static PyObject *analyze(PyObject *self, PyObject *boards) {
    return process(self, boards, ANALYZE);
}

static PyObject *solution_keys(PyObject *self, PyObject *boards) {
    return process(self, boards, SOLUTION_KEY);
}

static PyObject *solution_signatures(PyObject *self, PyObject *boards) {
    return process(self, boards, SOLUTION_SIGNATURE);
}

static PyObject *read_packed(PyObject *self, PyObject *args) {
    PyObject *boards;
    Py_buffer single = {0}, rows, puzzles, solutions;
    Py_ssize_t shard_rows = 0;
    unsigned long long seed;
    int augment;
    if (!PyArg_ParseTuple(args, "Oy*w*w*Kp|n", &boards, &rows, &puzzles, &solutions,
                          &seed, &augment, &shard_rows)) return NULL;
    Py_ssize_t n = rows.len / 4;
    PackedFiles src = {&single, 1, 0, 0};
    PyObject *result = NULL;
    if (shard_rows) {
        Py_ssize_t count = PyTuple_Check(boards) ? PyTuple_Size(boards) : 0;
        if (shard_rows < 0 || count <= 0 || count % 4) {
            PyErr_SetString(PyExc_ValueError, "Expected four groups per training shard");
            goto done;
        }
        src.count = (size_t)count;
        src.shard_rows = shard_rows;
        src.files = PyMem_Calloc(src.count, sizeof(Py_buffer));
        if (!src.files) {
            PyErr_NoMemory();
            goto done;
        }
    }
    for (size_t j = 0; j < src.count; ++j) {
        PyObject *file = shard_rows ? PyTuple_GetItem(boards, (Py_ssize_t)j) : boards;
        if (!file) goto done;
        if (shard_rows && file == Py_None) continue;  // Inactive group or shard.
        if (PyObject_GetBuffer(file, &src.files[j], PyBUF_SIMPLE) < 0) goto done;
        if (src.files[j].len % PACKED) {
            PyErr_SetString(PyExc_ValueError, "Invalid packed board buffer");
            goto done;
        }
    }
    if (rows.len % 4 || n > PY_SSIZE_T_MAX / CELLS ||
        puzzles.len != n * CELLS || solutions.len != n * CELLS) {
        PyErr_SetString(PyExc_ValueError, "Invalid packed batch buffers");
    } else {
        const uint8_t *ids = rows.buf;
        uint8_t *p = puzzles.buf, *s = solutions.buf;
        Py_ssize_t i = 0;
        Py_BEGIN_ALLOW_THREADS
#ifdef SUDOKU_AVX2
        if (use_vectors) {
            i = read_vectors(&src, ids, n, p, s, seed, augment);
        } else
#endif
        for (; i < n; ++i, p += CELLS, s += CELLS) {
            uint32_t id;
            memcpy(&id, ids + 4 * i, sizeof(id));
            const uint8_t *row = packed_row(&src, id);
            if (!row) break;
            if (augment ? augmented_pair(row, seed ^ id, p, s) : unpack_one(row, p, s)) break;
        }
        Py_END_ALLOW_THREADS
        if (src.unmapped)
            PyErr_SetString(PyExc_KeyError, "Unmapped training shard");
        else if (i != n)
            PyErr_Format(PyExc_ValueError, "Invalid packed board or row ID at batch index %zd", i);
        else
            result = Py_NewRef(Py_None);
    }
done:
    if (src.files) {
        for (size_t j = 0; j < src.count; ++j)
            if (src.files[j].obj) PyBuffer_Release(&src.files[j]);
        if (src.files != &single) PyMem_Free(src.files);
    }
    PyBuffer_Release(&solutions);
    PyBuffer_Release(&puzzles);
    PyBuffer_Release(&rows);
    return result;
}

static PyMethodDef methods[] = {
    {"count_solutions", count_solutions, METH_O, NULL},
    {"analyze", analyze, METH_O, NULL},
    {"solution_keys", solution_keys, METH_O, NULL},
    {"solution_signatures", solution_signatures, METH_O, NULL},
    {"read_packed", read_packed, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", NULL, sizeof(Table), methods
};

PyMODINIT_FUNC PyInit__native(void) {
    if (init_packed_rows()) return PyErr_Format(PyExc_RuntimeError, "Invalid band lookup table");
#ifdef SUDOKU_AVX2
    use_vectors = init_vectors();
#endif
    PyObject *m = PyModule_Create(&module);
    if (m) build_table(PyModule_GetState(m));
    return m;
}

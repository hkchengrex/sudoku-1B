"""C bindings for the generator and independent checks."""
import ctypes as ct
import numpy as np

from .. import _native

_RATING = np.dtype([
    ("branches", "i4"), ("clues", "u1"), ("rounds", "u1"),
    ("solutions", "u1"), ("level", "i1"),
])


def _boards(values):
    a = np.asarray(values)
    if a.ndim not in (1, 2) or a.shape[-1] != 81:
        raise ValueError("Expected shape (81,) or (N, 81)")
    if a.dtype.kind not in "iu":
        raise TypeError("Board digits must be integers")
    if a.size and (a.max() > 9 or (a.dtype.kind == "i" and a.min() < 0)):
        raise ValueError("Board digits must be in 0..9")
    if a.strides[-1] != 1:
        return np.ascontiguousarray(a, dtype=np.uint8)
    return a.astype(np.uint8, copy=False)


def count_solutions(boards):
    """Return 0, 1, or 2 (at least two solutions) per board."""
    a = _boards(boards)
    data = _native.count_solutions(a)
    return data[0] if a.ndim == 1 else np.frombuffer(data, np.uint8)


def analyze(boards):
    """Return a structured record per board, including the capped solution count.

    Unique boards have a difficulty level, parallel rounds of forced moves
    before search and median branch points over five uniqueness proofs. Other
    boards have level -1 and zero rounds and branches. Clues are always counted.
    """
    a = _boards(boards)
    records = np.frombuffer(_native.analyze(a), _RATING)
    return records[0] if a.ndim == 1 else records


def solution_keys(boards):
    """Return an 81-byte key per valid completed grid for split isolation.

    Keys ignore digit renaming, legal row and column permutations, and
    transposition. Two grids match only if one transforms into the other.
    """
    a = _boards(boards)
    keys = np.frombuffer(_native.solution_keys(a), "S81")
    return bytes(keys[0]) if a.ndim == 1 else keys


def signatures(solutions):
    return np.frombuffer(_native.solution_signatures(_boards(solutions)), np.uint64)


CANDIDATE = np.dtype([
    ("puzzle", "u1", 81), ("level", "u1"), ("clues", "u1"), ("rounds", "u1"),
    ("branches", "<i4"),
])
BOARDS = np.ctypeslib.ndpointer(np.uint8, ndim=2, flags="C_CONTIGUOUS")


def _array(dtype, ndim=1):
    return np.ctypeslib.ndpointer(dtype, ndim=ndim, flags="C_CONTIGUOUS")


def _check(result, function, args):
    if result:
        raise RuntimeError(f"{function.__name__} returned {result}")


def _map(pool, n, chunk, run):
    def work(i):
        run(slice(i, min(i+chunk, n)))

    for _ in pool.map(work, range(0, n, chunk)):
        pass


class Native:
    def __init__(self):
        lib = self.lib = ct.CDLL(_native.__file__)
        if lib.records_init():
            raise RuntimeError("Invalid band lookup table")
        lib.catalog_extract.argtypes = [_array("u1"), ct.c_size_t, _array("<u8"), ct.c_int, BOARDS]
        lib.shortlist.argtypes = [BOARDS, _array("<u8", 2), ct.c_int, _array(CANDIDATE, 2)]
        lib.encode_answers.argtypes = lib.decode_answers.argtypes = [BOARDS, ct.c_int, BOARDS]
        lib.pack.argtypes = [BOARDS, _array(CANDIDATE), ct.c_int, BOARDS, _array("<u2")]
        lib.unpack.argtypes = [BOARDS, ct.c_int, BOARDS, BOARDS, _array("u1")]
        for fn in (lib.catalog_extract, lib.shortlist, lib.pack, lib.unpack,
                   lib.encode_answers, lib.decode_answers):
            fn.errcheck = _check

    def extract(self, path, ids, out):
        if out.shape != (len(ids), 81) or not len(ids):
            raise ValueError("Expected nonempty class IDs and an output board per ID")
        data = np.memmap(path, mode="r", dtype="u1")
        self.lib.catalog_extract(data, len(data), ids, len(ids), out)

    def encode(self, boards, out):
        if boards.shape != (len(boards), 81) or out.shape != (len(boards), 13):
            raise ValueError("Expected one 13-byte code per solution")
        self.lib.encode_answers(boards, len(boards), out)

    def decode(self, codes):
        if codes.shape != (len(codes), 13):
            raise ValueError("Expected 13-byte solutions")
        boards = np.empty((len(codes), 81), np.uint8)
        self.lib.decode_answers(codes, len(codes), boards)
        return boards

    def shortlist(self, solutions, seeds, pool):
        n = len(solutions)
        if solutions.shape != (n, 81) or seeds.shape != (n, 16):
            raise ValueError("Expected 16 seeds per solution")
        result = np.empty((n, 3), CANDIDATE)

        def run(s):
            self.lib.shortlist(solutions[s], seeds[s], len(result[s]), result[s])

        _map(pool, n, 32, run)
        return result

    def ratings(self, puzzles, pool):
        """Rate puzzles whose uniqueness was already checked by the generator."""
        n = len(puzzles)
        if puzzles.shape != (n, 81):
            raise ValueError("Expected puzzles of shape (N, 81)")
        from serate import rate_many
        result = np.empty(n, "<i4")

        def run(s):
            scores = rate_many(map(bytes, puzzles[s]), assume_unique=True)
            result[s] = np.rint(np.asarray(scores) * 10).astype(np.int32)

        _map(pool, n, 64, run)
        return result

    def pack(self, solutions, selected):
        n = len(selected)
        if solutions.shape != (n, 81) or selected.shape != (n,):
            raise ValueError("Expected one answer and mask per row")
        packed = np.empty((n, 23), "u1")
        totals = np.empty(n, "<u2")
        self.lib.pack(solutions, selected, n, packed, totals)
        return packed, totals

    def unpack(self, packed):
        n = len(packed)
        if packed.shape != (n, 23):
            raise ValueError("Expected 23 bytes per packed board")
        p, s = (np.empty((n, 81), "u1") for _ in range(2))
        flags = np.empty(n, "u1")
        self.lib.unpack(packed, n, p, s, flags)
        return p, s, flags

"""Recompute the packed board measurements independently of mask selection."""
import numpy as np

from .native import analyze, count_solutions


def candidate_totals(p):
    digits = (1 << p.astype(np.uint16)).reshape(-1, 9, 9)
    rows = np.bitwise_or.reduce(digits, axis=2, keepdims=True)
    cols = np.bitwise_or.reduce(digits, axis=1, keepdims=True)
    boxes = np.bitwise_or.reduce(digits.reshape(-1, 3, 3, 3, 3), axis=(2, 4))
    used = rows | cols | boxes.repeat(3, axis=1).repeat(3, axis=2)
    legal = np.bitwise_count(1022 & ~used.reshape(-1, 81))
    return (legal * (p == 0)).sum(axis=1, dtype=np.uint16)


def redundant(p):
    rows, cells = np.nonzero(p)
    trials = p[rows]
    trials[np.arange(len(rows)), cells] = 0
    multiple = count_solutions(trials)
    if not np.all(multiple > 0):
        raise ValueError("Unsolvable grid after deleting a clue")
    return np.bincount(rows[multiple == 1], minlength=len(p))


def examine(native, pool, values, labels, seed, number, *, full=False):
    puzzles, _, flags = native.unpack(np.ascontiguousarray(values["boards"]))
    raw = analyze(puzzles)
    if np.any(raw["solutions"] != 1):
        raise ValueError(f"Nonunique puzzle in block {number}")
    if not np.array_equal(flags, raw["level"] == 2):
        raise ValueError(f"Invalid singles flag in block {number}")
    for field in ("branches", "rounds", "clues"):
        if not np.array_equal(values[field], raw[field]):
            raise ValueError(f"Incorrect {field} in block {number}")
    if not np.array_equal(candidate_totals(puzzles), values["initial_candidate_total"]):
        raise ValueError(f"Incorrect candidate total in block {number}")

    # Random rows within each bin avoid the quota assignment's row-order bias.
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(27, number)))
    sample = np.concatenate([rng.choice(np.flatnonzero(labels == i),
                                        min(64, len(values)//4), replace=False)
                             for i in range(4)])
    if full:
        sample = np.arange(len(values))
    selected = puzzles[sample]
    for start in range(0, len(selected), 2048):
        if np.any(redundant(selected[start:start+2048])):
            raise ValueError(f"Redundant clue in block {number}")
    if not np.array_equal(native.ratings(selected, pool), values["ser_tenths"][sample]):
        raise ValueError(f"Incorrect rating in block {number}")
    return len(sample)

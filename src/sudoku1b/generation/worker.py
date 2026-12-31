"""Generate and grade one block of independent solution classes."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .native import Native, solution_keys
from .selection import groups, retain_first


RECORD = np.dtype([
    ("boards", "u1", 23), ("branches", "<i4"), ("initial_candidate_total", "<u2"),
    ("clues", "u1"), ("rounds", "u1"), ("ser_tenths", "u1"),
])


def mask_seeds(seed, start, n):
    # Offset each independent PCG stream by the global class index. Changing
    # worker count or retrying a job does not change the deletion orders.
    def draw(channel):
        rng = np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(channel,)))
        rng.advance(start)
        return rng.random_raw(n)

    return np.stack([draw(i) for i in (1, *range(12, 27))], axis=1)


def distinct(p):
    # Every solution class is distinct. A repeated puzzle can only be
    # another pick from the same row, usually the first mask also ranking high.
    same01 = (p[:, 0] == p[:, 1]).all(axis=1)
    same02 = (p[:, 0] == p[:, 2]).all(axis=1)
    same12 = (p[:, 1] == p[:, 2]).all(axis=1)
    keep = np.ones(p.shape[:2], bool)
    keep[:, 1] = ~same01
    keep[:, 2] = ~(same02 | same12)
    return keep, same01, same02, same12


def score(native, candidates, pool):
    """Rate distinct masks in C, then restore the original three-column order."""
    p = candidates["puzzle"]
    keep, same01, same02, same12 = distinct(p)
    raw = native.ratings(p[keep], pool)
    if np.any((raw < 10) | (raw >= 200)):
        raise ValueError("Invalid rating or native solver error")
    ratings = np.empty(keep.shape, "u1")
    ratings[keep] = raw
    ratings[same01, 1] = ratings[same01, 0]
    ratings[same02, 2] = ratings[same02, 0]
    ratings[same12, 2] = ratings[same12, 1]
    return ratings, len(raw)


def finish(native, solutions, candidates, scores):
    """Select one mask per grid and check the records."""
    n = len(solutions)
    tenths, rated = scores
    labels = groups(candidates["branches"], tenths)
    pick, chosen = retain_first(labels)
    rows = np.arange(n)
    selected = candidates[rows, pick]
    packed, totals = native.pack(solutions, selected)
    values = np.empty(n, RECORD)
    values["boards"] = packed
    values["initial_candidate_total"] = totals
    for name in ("branches", "rounds", "clues"):
        values[name] = selected[name]
    values["ser_tenths"] = tenths[rows, pick]
    p, s, flags = native.unpack(packed)
    if not (np.array_equal(p, selected["puzzle"]) and np.array_equal(s, solutions)
            and np.array_equal(flags, selected["level"] == 2)):
        raise ValueError("Compact puzzle round trip failed")
    info = dict(candidates=rated, picks=np.bincount(pick, minlength=3).tolist(),
                eligible=[int((labels == j).any(axis=1).sum()) for j in range(4)])
    return values, chosen, info


def generate_block(native, pool, solutions, seed, offset):
    """Use global offsets so block retries and worker counts preserve the draw."""
    seeds = mask_seeds(seed, offset, len(solutions))
    candidates = native.shortlist(solutions, seeds, pool)
    return finish(native, solutions, candidates, score(native, candidates, pool))


def generate_puzzles(solutions, *, seed=20270107, offset=0, workers=4):
    """Create one balanced block from N supplied solved grids.

    Inputs must be distinct classes, in the desired orientation. Return a packed
    record array and difficulty labels in input order. Infeasible quotas raise
    ValueError. Use a few thousand solutions or more for reliable balancing.
    """
    solutions = np.ascontiguousarray(solutions)
    if (solutions.dtype != np.uint8 or solutions.ndim != 2 or solutions.shape[1] != 81
            or not len(solutions) or len(solutions) % 4 or offset < 0):
        raise ValueError("Expected a positive multiple of four uint8 solutions of length 81")
    if len(np.unique(solution_keys(solutions))) != len(solutions):
        raise ValueError("Repeated solution class")
    with ThreadPoolExecutor(workers) as pool:
        records, labels, _ = generate_block(Native(), pool, solutions, seed, offset)
        return records, labels

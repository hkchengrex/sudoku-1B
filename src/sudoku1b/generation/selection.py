"""Keep one puzzle per class with equal representation of the four difficulty groups."""
import itertools

import numpy as np


def groups(branches, tenths):
    if np.any(branches < 0) or np.any((tenths < 10) | (tenths >= 200)):
        raise ValueError("Invalid or missing difficulty measurements")
    return np.where(branches == 0, 0, 1 + np.searchsorted([65, 80], tenths, side="right"))


def retain_first(labels):
    """Fill four equal groups while changing as few first draws as possible.

    A move costs +1 for leaving the first mask, -1 for returning to it and
    zero for switching between alternatives. This is successive shortest
    path assignment with only four bins. Routes through a full bin let us
    recover from a locally tempting move that would otherwise block a quota.
    """
    n = len(labels)
    if labels.shape != (n, 3) or n % 4 or np.any((labels < 0) | (labels > 3)):
        raise ValueError("Expected three choices per class and a multiple of four classes")
    feasible = [(labels == i).any(axis=1) for i in range(4)]
    original = labels[:, 0]
    current = original.copy()
    extra = np.bincount(current, minlength=4) - n//4
    while extra.any():
        edges = {}
        for src, dst in itertools.permutations(range(4), 2):
            ids = np.flatnonzero((current == src) & feasible[dst])
            if not len(ids):
                continue
            cost = (original[ids] == src).astype(np.int8) - (original[ids] == dst)
            minimum = int(cost.min())
            edges[src, dst] = (minimum, ids[cost == minimum])
        best = None
        for k in range(2, 5):
            for path in itertools.permutations(range(4), k):
                if extra[path[0]] <= 0 or extra[path[-1]] >= 0:
                    continue
                legs = list(itertools.pairwise(path))
                if all(edge in edges for edge in legs):
                    # Resolve ties in the order used by the original study.
                    rank = (sum(edges[e][0] for e in legs), k, path[0],
                            tuple(-i for i in path[1:]))
                    if best is None or rank < best[0]:
                        best = rank, legs
        if best is None:
            raise ValueError("The shortlists cannot fill the four quotas")
        legs = best[1]
        start, end = legs[0][0], legs[-1][1]
        send = min(extra[start], -extra[end], *(len(edges[e][1]) for e in legs))
        for edge in legs:
            current[edges[edge][1][:send]] = edge[1]
        extra[start] -= send
        extra[end] += send
    pick = (labels == current[:, None]).argmax(axis=1)
    return pick, current

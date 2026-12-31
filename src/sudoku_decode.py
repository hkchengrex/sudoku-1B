"""Read Sudoku training rows and decode a 23-byte board. Requires only NumPy."""

from functools import lru_cache
from itertools import permutations
import json
from math import factorial
from operator import index
from pathlib import Path

import numpy as np


def training_rows(group, start, count, *, column="boards", root="."):
    """Read consecutive rows of a single training group, including across shards."""
    group, start, count = map(index, (group, start, count))
    folder = Path(root) / "train"
    run = json.loads((folder / "run.json").read_bytes())
    if group not in range(4) or start < 0 or count < 1 or start + count > run["quotas"][group]:
        raise ValueError("Expected a nonempty row range within one training group")
    if column not in ("boards", "branches", "ser_tenths", "rounds", "clues", "initial_candidate_total"):
        raise ValueError("Unknown training column")
    parts = []
    size = run["shard_rows"]
    while count:
        shard, offset = divmod(start, size)
        path = folder / f"group_{group}" / f"{shard:05d}" / f"{column}.npy"
        n = min(count, size - offset)
        rows = np.load(path, mmap_mode="r")[offset:offset + n]
        if len(rows) != n:
            raise ValueError(f"Short shard in {path}")
        parts.append(rows)
        start += n
        count -= n
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


@lru_cache(maxsize=1)
def _second_rows():
    # Each entry points into the first row. Reusing a digit in the same
    # three-column stack would repeat it in its box.
    return tuple(p for p in permutations(range(9))
                 if all(i // 3 != j // 3 for i, j in enumerate(p)))


def _unrank(digits, rank):
    """Select a permutation in lexicographic order."""
    left = sorted(digits)
    if rank >= factorial(len(left)):
        raise ValueError("Invalid permutation rank")
    result = []
    while left:
        i, rank = divmod(rank, factorial(len(left) - 1))
        result.append(left.pop(i))
    return result


def _missing(cells, size):
    missing = set(range(1, 10)).difference(cells)
    if len(missing) != size:
        raise ValueError("Inconsistent solution digits")
    return missing


def _band(code):
    # Each of the three boxes has 3! ways to fill its last three cells.
    pair, third = divmod(code, 6**3)
    first, second = divmod(pair, 12096)
    a = _unrank(range(1, 10), first)
    b = [a[j] for j in _second_rows()[second]]
    c = []
    for i, place in zip((0, 3, 6), (36, 6, 1)):
        digits = _missing(a[i:i+3] + b[i:i+3], 3)
        c.extend(_unrank(digits, third // place % 6))
    return a + b + c


def decode(row):
    """Return (puzzle, solution) as 9 x 9 uint8 arrays. Blanks are zero."""
    data = bytes(row)
    if len(data) != 23 or data[22] & 128:
        raise ValueError("Expected one packed board with its reserved bit clear")
    word = int.from_bytes(data, "little")
    mask = (1 << 40) - 1
    cells = _band(word & mask) + _band((word >> 40) & mask) + [0] * 27

    # Eight columns determine the bottom band. Each row fixes its last cell.
    bottom = (word >> 80) & ((1 << 21) - 1)
    for j in range(7, -1, -1):
        bottom, rank = divmod(bottom, 6)
        cells[54+j::9] = _unrank(_missing(cells[j:54:9], 3), rank)
    if bottom:
        raise ValueError("Invalid bottom band rank")
    for start in range(54, 81, 9):
        cells[start+8] = _missing(cells[start:start+8], 1).pop()

    solution = np.array(cells, dtype=np.uint8).reshape(9, 9)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    givens = bits[101:182].reshape(9, 9)
    return solution * givens, solution

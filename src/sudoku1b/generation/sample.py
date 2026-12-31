"""Sample distinct uniform class IDs, exclude evaluation and randomize the view."""
from collections import deque
import itertools
import struct

import numpy as np

from .native import signatures


CLASSES = 5_472_730_538


def ordered_blocks(pool, function, items, limit):
    """Bound queued arrays while preserving order on Python 3.12 and newer."""
    pending = deque()
    for item in items:
        pending.append(pool.submit(function, item))
        if len(pending) == limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


class ReservedClasses:
    """One bit per catalog class (684 MB), independent of the release size."""

    def __init__(self):
        self.bits = np.zeros((CLASSES + 7) // 8, "u1")
        self.count = 0

    def add(self, ids):
        if len(ids) and ids.max() >= CLASSES:
            raise ValueError("Invalid catalog class ID")
        # Multiple IDs may share a byte, so ordinary indexed |= loses bits.
        np.bitwise_or.at(self.bits, ids >> 3, (1 << (ids & 7)).astype("u1"))
        self.count += len(ids)

    def check(self):
        occupied = sum(int(np.bitwise_count(self.bits[i:i+2**22]).sum())
                       for i in range(0, len(self.bits), 2**22))
        if occupied != self.count:
            raise ValueError("Invalid or repeated class ID across releases")

    def available(self, ids):
        keep = np.empty(len(ids), bool)
        for start in range(0, len(ids), 2**20):
            part = ids[start:start+2**20]
            keep[start:start+len(part)] = ((self.bits[part >> 3] >> (part & 7)) & 1) == 0
        return keep


def catalog_index(folder):
    files = [folder / f"band{i:03d}.sud" for i in range(1, 417)]
    counts = []
    for i, path in enumerate(files, 1):
        with path.open("rb") as f:
            magic, band, blocks, count = struct.unpack("<8sIIQ", f.read(24))
        if magic != b"SUDCAT1\n" or band != i or bool(blocks) != bool(count):
            raise ValueError(f"Bad catalog header in {path}")
        counts.append(count)
    if sum(counts) != CLASSES:
        raise ValueError("Unexpected class count")
    return files, np.cumsum([0, *counts], dtype=np.uint64)


def draw_ids(count, rng, reserved=None):
    # Rejection removes repeated classes. Conditional on its size the set
    # is uniform. Choose the retained subset *after* randomizing its order.
    spare = max(64, count//10000)
    n = count+spare
    proposed = n + n*n//CLASSES
    if reserved is not None:
        remaining = CLASSES - reserved.count
        if remaining < n:
            raise ValueError("Insufficient unused catalog classes")
        proposed = proposed * CLASSES // remaining
    draws = rng.integers(CLASSES, size=proposed, dtype=np.uint64)
    draws.sort()
    keep = np.empty(len(draws), bool)
    keep[0] = True
    np.not_equal(draws[1:], draws[:-1], out=keep[1:])
    if reserved is not None:
        keep &= reserved.available(draws)
    ids = draws[keep]
    del draws, keep
    while len(ids) < n:
        extra = rng.integers(CLASSES, size=n-len(ids), dtype=np.uint64)
        proposed += len(extra)
        if reserved is not None:
            extra = extra[reserved.available(extra)]
        ids = np.union1d(ids, extra)
    return ids, proposed


def sample_pool(folder, held, native, pool, count, seed, *, reserved=None, shard=None,
                ids_only=False):
    """Visit each band file in order, then shuffle before assigning quotas.

    Stage only 13 bytes per solution. Sorted IDs are unique globally, so
    neither a hash of the entire corpus nor per-shard deduplication is needed.
    """
    files, offsets = catalog_index(folder)
    key = (0,) if shard is None else (29, shard)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
    ids, proposed = draw_ids(count, rng, reserved)
    edges = np.searchsorted(ids, offsets)
    codes = None if ids_only else np.empty((len(ids), 13), dtype=np.uint8)
    keep = np.ones(len(ids), bool)

    def read(part):
        i, lo, hi = part
        boards = np.empty((hi-lo, 81), np.uint8)
        native.extract(files[i], ids[lo:hi]-offsets[i], boards)
        if codes is not None:
            native.encode(boards, codes[lo:hi])
        tags = signatures(boards)
        matches = held.candidates(tags)
        for j in matches:
            if held.contains(tags[j], boards[j]):
                keep[lo+j] = False
        return len(matches)

    chunk = 65536
    parts = ((i, lo, min(lo+chunk, end))
             for i, (start, end) in enumerate(itertools.pairwise(edges))
             for lo in range(start, end, chunk))
    matches = sum(pool.map(read, parts))
    indices = np.arange(len(ids), dtype=np.uint32)[keep]
    if len(indices) < count:
        raise ValueError("Insufficient eligible IDs after evaluation exclusions")
    rng.shuffle(indices)
    stats = dict(proposed=proposed, repeated=proposed-len(ids),
                 held_out=len(ids)-len(indices), signatures_checked=matches)
    if reserved is not None:
        stats["repeated_or_reserved"] = stats.pop("repeated")
    return ids, codes, indices[:count], rng.spawn(3), stats


def views(native, codes, indices, streams):
    """Apply independent random Sudoku symmetries to the selected answers."""
    solutions = native.decode(codes[indices])
    axes_rng, transpose_rng, digits_rng = streams
    n = len(solutions)
    # Each axis permutes its three groups, then the three lines within each group.
    triples = np.broadcast_to(np.arange(3), (n, 2, 4, 3))
    orders = axes_rng.permuted(triples, axis=-1)
    axes = (3 * orders[:, :, 0, :, None] + orders[:, :, 1:, :]).reshape(n, 2, 9)
    rows, cols = axes[:, 0, :, None], axes[:, 1, None, :]
    transpose = transpose_rng.random((n, 1, 1)) < 0.5
    cells = np.where(transpose, 9 * cols + rows, 9 * rows + cols).reshape(n, 81)

    digits = np.zeros((n, 10), dtype=np.uint8)
    digits[:, 1:] = digits_rng.permuted(np.broadcast_to(np.arange(1, 10), (n, 9)), axis=1)
    boards = np.arange(n)[:, None]

    return digits[boards, solutions[boards, cells]]

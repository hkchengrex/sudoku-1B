"""Read the finalized NumPy splits and sample independent Sudoku solution classes."""
from collections import deque
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from itertools import groupby, islice
from operator import index, itemgetter
from pathlib import Path
from threading import Lock
import weakref

import numpy as np

from . import _native


@dataclass(frozen=True, eq=False)
class Batch:
    """Paired uint8 arrays of shape (N, 81). Validation includes group labels."""

    puzzles: np.ndarray
    solutions: np.ndarray
    groups: np.ndarray | None = None

    def __len__(self):
        return len(self.puzzles)


def _release_buffer(pool_ref, data):
    pool = pool_ref()
    if pool is not None:
        pool.append(data)


def _batch_buffer(pool, rows):
    """Recycle storage only after the last NumPy view releases its owner."""
    data = pool.pop() if pool else np.empty((2, rows, 81), dtype=np.uint8)
    # Slices keep the array created by frombuffer alive, even if a caller
    # discards the Batch but retains one board or a view of a board.
    owner = np.frombuffer(data.data, dtype=np.uint8)
    weakref.finalize(owner, _release_buffer, weakref.ref(pool), data)
    return owner.reshape(data.shape)


def decode_chunks(n, fill, pool):
    """Partition a batch into disjoint slices of at most 1,024 boards per task."""
    if pool is None or n < 2:
        fill(slice(None))
        return
    # Use several workers even for small batches.
    chunk = min(1024, (n + 3) // 4)
    for _ in pool.map(fill, (slice(i, i + chunk) for i in range(0, n, chunk))):
        pass


class PackedSplit:
    """Read-only maps. Verify each column once, when it is first needed."""

    def __init__(self, root, split):
        if split not in ("train", "val"):
            raise ValueError("Expected train or val")
        self.name = split
        root = Path(root)
        raw = (root / "dataset.json").read_bytes()
        self.dataset_id = sha256(raw).hexdigest()
        dataset = json.loads(raw)
        folder = root / split
        raw = (folder / "run.json").read_bytes()
        if sha256(raw).hexdigest() != dataset["manifests"][split]:
            raise ValueError(f"Wrong {split} manifest")
        run = json.loads(raw)
        n = run["count"]
        if (run["split"] != split or n != dataset[split] or not 0 < n < 2**32
                or n % 4 or run["quotas"] != [n // 4] * 4
                or any(run[k] != dataset[k] for k in ("plan", "worker"))):
            raise ValueError(f"Invalid {split} metadata")

        self._folder = folder.resolve()
        self._hashes = run["sha256"]
        self._count = n
        if split == "val":
            self.boards = self._column("boards", "u1", (n, 23))
            self.bins = self._column("bins", "<u4", (4, n // 4))
            return
        self.shard_rows = run.get("shard_rows")
        if (type(self.shard_rows) is not int or not 0 < self.shard_rows < 2**30
                or run.get("order") != "shuffled_within_blocks"):
            raise ValueError("Expected training data in shuffled difficulty shards")
        shards = (n // 4 + self.shard_rows - 1) // self.shard_rows
        if 4 * shards > len(self._hashes):
            raise ValueError("Missing training shard checksums")
        # Each slot holds a read-only mapping. Unused groups may be absent on disk.
        self.boards = (None,) * (4 * shards)
        self._lock = Lock()

    def _column(self, name, dtype, shape):
        path = self._folder / f"{name}.npy"
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != self._hashes[name]:
                raise ValueError(f"Checksum mismatch in {path}")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
            raise ValueError(f"Incorrect layout in {path}")
        return a

    def _open_shards(self, slots):
        with self._lock:
            maps = list(self.boards)
            for slot in slots:
                if slot >= len(maps):
                    raise ValueError("Invalid packed row ID")
                if maps[slot] is None:
                    shard, group = divmod(int(slot), 4)
                    name = f"group_{group}/{shard:05d}/boards"
                    n = min(self.shard_rows, len(self) // 4 - shard * self.shard_rows)
                    maps[slot] = self._column(name, "u1", (n, 23))
            self.boards = tuple(maps)

    def __len__(self):
        return self._count

    def read(self, rows, seed=None, *, out=None, pool=None):
        """Decode logical IDs. Training ID 4*r + g means row r in group g."""
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("Expected one-dimensional integer row IDs")
        if rows.size and ((rows.dtype.kind == "i" and rows.min() < 0) or rows.max() >= len(self)):
            raise ValueError("Invalid packed row ID")
        rows = np.ascontiguousarray(rows, dtype=np.uint32)
        shard_rows = self.shard_rows if isinstance(self.boards, tuple) else 0
        if seed is not None and not 0 <= index(seed) < 2**64:
            raise ValueError("Expected an unsigned 64-bit augmentation seed")
        n = len(rows)
        if out is None:
            out = np.empty((2, n, 81), dtype=np.uint8)
        if (out.shape != (2, n, 81) or out.dtype != np.uint8 or not out.flags.writeable
                or not all(a.flags.c_contiguous for a in out) or np.shares_memory(*out)):
            raise ValueError("Expected two writable (N, 81) uint8 buffers")

        def fill(s):
            ids = rows[s]
            args = (ids, out[0, s], out[1, s], 0 if seed is None else index(seed),
                    seed is not None, shard_rows)
            try:
                _native.read_packed(self.boards, *args)
            except KeyError:
                # Scan IDs only on the first visit to a new shard. Retrying
                # is deterministic since each row has its own symmetry seed.
                self._open_shards(np.unique((ids // (4 * shard_rows)) * 4 + (ids & 3)))
                _native.read_packed(self.boards, *args)

        decode_chunks(n, fill, pool)
        return Batch(*out)

    def _prefetch(self, batches, capacity, workers):
        """Decode several batches per job, returning the buffers in input order."""
        capacity, workers = index(capacity), index(workers)
        if capacity < 1 or workers < 1:
            raise ValueError("Expected a positive batch size and worker count")
        # Large independent reads keep the native workers busy even for small
        # training batches. Bound both the read-ahead and per-job memory.
        per_job = max(1, min(256, 32768 // capacity))
        batches = iter(batches)

        def fill(seq, storage):
            buf = np.asarray(storage)
            lo = 0
            # A short epoch tail may be followed by a different symmetry seed.
            for view, group in groupby(seq, key=itemgetter(1)):
                parts = [rows for rows, _ in group]
                rows = np.concatenate(parts) if len(parts) > 1 else parts[0]
                hi = lo + len(rows)
                self.read(rows, view, out=buf[:, lo:hi])
                lo = hi
            return storage, [len(rows) for rows, _ in seq]

        pending = deque()
        # Only full chunks share a size. A short tail needs no spare capacity.
        free = deque(maxlen=workers * 3)
        chunk_rows = per_job * capacity
        with ThreadPoolExecutor(workers) as pool:
            while True:
                while len(pending) < workers * 3:
                    seq = list(islice(batches, per_job))
                    if not seq:
                        break
                    n = sum(len(r) for r, _ in seq)
                    storage = (_batch_buffer(free, n) if n == chunk_rows
                               else np.empty((2, n, 81), dtype=np.uint8))
                    pending.append(pool.submit(fill, seq, storage))
                if not pending:
                    return
                yield pending.popleft().result()

    def validation(self):
        """Materialize the fixed validation split once, in the original orientation."""
        if self.name != "val":
            raise ValueError("Expected the validation split")
        batch = self.read(np.arange(len(self), dtype=np.uint32))
        groups = np.full(len(self), 255, np.uint8)
        for group, ids in enumerate(self.bins):
            groups[ids] = group
        if np.any(groups == 255):
            raise ValueError("Invalid validation group index")
        return Batch(batch.puzzles, batch.solutions, groups=groups)


class OfflineSampler:
    """Read each active group in order without replacement, in the requested proportions."""

    def __init__(self, split, *, seed, weights=(1, 1, 1, 1)):
        if split.name != "train":
            raise ValueError("Expected the training split")
        self.split = split
        self.seed = index(seed)
        weights = np.asarray(weights, dtype=np.float64)
        if (weights.shape != (4,) or not np.isfinite(weights).all()
                or weights.min() < 0 or weights.max() == 0 or self.seed < 0):
            raise ValueError("Expected a nonnegative seed and four nonnegative weights with positive sum")
        # The largest weight consumes its whole group. Others get proportional quotas.
        quotas = np.rint((weights / weights.max()) * (len(split) // 4))
        self.quotas = tuple(map(int, quotas))
        self.epoch_size = sum(self.quotas)
        self._equal = self.epoch_size == len(split)
        # Later shards are verified only when first reached.
        split._open_shards(g for g, quota in enumerate(self.quotas) if quota)

    def _prefix(self, n):
        # Partition a cumulative row count. Rounding the remaining fraction
        # at each cut is monotone, even with tiny batches or zero-weight bins.
        remaining = self.epoch_size
        result = []
        for quota in self.quotas:
            take = (n * quota + remaining // 2) // remaining if remaining else 0
            result.append(take)
            n -= take
            remaining -= quota
        return result

    def batches(self, count, batch_size, *, start=0):
        """Yield (row IDs, symmetry seed). Resume directly from a presentation offset."""
        count, batch_size, start = map(index, (count, batch_size, start))
        if count < 0 or start < 0 or batch_size < 1:
            raise ValueError("Expected nonnegative offsets and positive batch size")
        while count:
            epoch, pos = divmod(start, self.epoch_size)
            rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(epoch,)))
            view = rng.bit_generator.random_raw()
            while count and pos < self.epoch_size:
                # Complete the same logical batch even for a start or stop inside it.
                first = pos - pos % batch_size
                last = min(first + batch_size, self.epoch_size)
                n = min(count, last - pos)
                if self._equal:
                    ids = np.arange(pos, pos + n, dtype=np.uint32)
                else:
                    spans = zip(self._prefix(first), self._prefix(last))
                    ids = np.concatenate([np.arange(4*lo + g, 4*hi + g, 4, dtype=np.uint32)
                                          for g, (lo, hi) in enumerate(spans) if hi > lo])
                    ids = ids[pos - first:pos - first + n]
                yield ids, view
                pos += n
                start += n
                count -= n

    def load(self, batch_size, *, count=None, start=0, workers=4, augment=True):
        """Yield decoded NumPy batches. By default stop at the end of the first pass."""
        if count is None:
            count = self.epoch_size - index(start)
        batches = self.batches(count, batch_size, start=start)
        if not augment:
            batches = ((rows, None) for rows, _ in batches)
        for buf, sizes in self.split._prefetch(batches, batch_size, workers):
            lo = 0
            for n in sizes:
                yield Batch(*buf[:, lo:lo + n])
                lo += n

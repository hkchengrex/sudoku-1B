"""Stage a fresh dataset or add training shards to a verified release."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import groupby
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import assemble
from .native import solution_keys, signatures
from .blocks import (BLOCK, CODE_BYTES, TRAIN, VAL, digest, encode, file_digest,
                     layout, load_plan, publish, read_input)
from .sample import CLASSES, ReservedClasses, ordered_blocks, sample_pool, views


class HeldOut:
    """Index possible overlaps by signature and resolve collisions by exact key."""

    def __init__(self, solutions):
        tags = signatures(solutions)
        order = tags.argsort()
        self.tags = tags[order]
        self.solutions = solutions[order]

    def candidates(self, tags):
        if not len(self.tags):
            return ()
        indices = self.tags.searchsorted(tags)
        return np.flatnonzero(self.tags.take(indices, mode="clip") == tags)

    def contains(self, tag, solution):
        first = self.tags.searchsorted(tag)
        last = self.tags.searchsorted(tag, side="right")
        return first < last and solution_keys(solution) in solution_keys(self.solutions[first:last])


def external(root):
    from .exclusions import SOURCES

    solutions, hashes = [], {}
    for name, (n, _, _, _, expected) in SOURCES.items():
        path = root / f"{name}.npy"
        pairs = np.load(path, mmap_mode="r", allow_pickle=False)
        hashes[path.name] = file_digest(path)
        if pairs.shape != (n, 2, 81) or pairs.dtype != np.uint8 or hashes[path.name] != expected:
            raise ValueError(f"Unexpected exclusion file {path}")
        solutions.append(pairs[:, 1])
    return HeldOut(np.concatenate(solutions)), hashes


@contextmanager
def pending_job(folder):
    """Publish complete staging files together. A failed replay leaves no partial job."""
    if folder.exists():
        raise FileExistsError(f"Choose a new job directory, {folder} already exists")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        pending = Path(tmp)/"job"
        pending.mkdir()
        yield pending
        pending.rename(folder)


def recover_classes(catalog, held, native, pool, seed, base, file):
    """Replay only the catalog draws. The original masks and scores are never recomputed."""
    reserved = ReservedClasses()
    size = 4 * base["shard_rows"]
    first = base["original_train"]
    digest_ids = sha256()
    for shard in [None, *range(first // size, base["train"] // size)]:
        n = first + base["val"] if shard is None else size
        ids, _, order, _, _ = sample_pool(
            catalog, held, native, pool, n, seed, ids_only=True, shard=shard,
            reserved=None if shard is None else reserved)
        for i in range(0, n, 2**20):
            selected = ids[order[i:i+2**20]].astype("<u8", copy=False)
            file.write(selected)
            digest_ids.update(selected)
            reserved.add(selected)
        del ids, order
    if digest_ids.hexdigest() != base["classes"]:
        raise ValueError("Replayed class IDs differ from the base release")
    reserved.check()
    print(f"Recovered and verified {reserved.count:,} existing classes", flush=True)
    return reserved


def stage_draw(draw, blocks, native, workers, f, g, checks, start, reserved):
    ids, codes, order, streams, stats = draw
    print(f"Reserved {len(order):,} classes in {perf_counter()-start:.1f}s. {stats}", flush=True)
    rngs = [stream.spawn(len(blocks)) for stream in streams]

    def prepare(b):
        pos = b.offset - blocks[0].offset
        indices = order[pos:pos+b.count]
        number = b.number - blocks[0].number
        s = views(native, codes, indices, [stream[number] for stream in rngs])
        inputs = np.empty((b.count, CODE_BYTES), "u1")
        native.encode(s, inputs)
        return inputs, ids[indices]

    # Bound the large temporary arrays used by the symmetry transform.
    with ThreadPoolExecutor(min(6, workers)) as views_pool:
        for i, (inputs, selected) in enumerate(ordered_blocks(views_pool, prepare, blocks, 8), 1):
            f.write(inputs)
            g.write(selected.astype("<u8", copy=False))
            if reserved is not None:
                reserved.add(selected)
            checks.append(digest(inputs))
            if i % 100 == 0 or i == len(blocks):
                print(f"Staged {len(checks)} blocks in {perf_counter()-start:.1f}s", flush=True)
    return stats


def stage(folder, catalog, root, native, workers, seed=None, train=None, val=None, block=None,
          *, extend=None):
    base = None
    if extend is not None:
        if train is None or any(arg is not None for arg in (val, seed, block)):
            raise ValueError("With --extend specify the final --train count and inherit seed, block and val")
        dataset, _, base = assemble.verify_dataset(extend)
        train, val = train - base["train"], 0
        seed, block = dataset["seed"], dataset["block"]
        if dataset["catalog_classes"] != CLASSES or dataset["masks"] != 16:
            raise ValueError("Unsupported base catalog or mask policy")
    else:
        seed = 20270107 if seed is None else seed
        train = TRAIN if train is None else train
        val = VAL if val is None else val
        block = BLOCK if block is None else block
    step = 4 * (base["shard_rows"] if base else assemble.SHARD_ROWS)
    blocks = layout(train, val, block, base=base, draw_rows=step)
    held, tests = external(root)
    if base and dataset["tests"] != tests:
        raise ValueError("The external tests changed since the base release")
    start = perf_counter()
    checks = []
    with pending_job(folder) as job:
        with (ThreadPoolExecutor(workers) as pool, (job/"inputs.bin").open("xb") as f,
              (job/"classes.bin").open("xb") as g):
            reserved = None
            if base:
                reserved = recover_classes(catalog, held, native, pool, seed, base, g)
            elif train > step:
                reserved = ReservedClasses()

            def draw_number(b):
                return 0 if b.split == "val" else b.start // step

            stats = []
            for i, group_iter in groupby(blocks, key=draw_number):
                group = list(group_iter)
                shard = (base["train"] // step if base else 0) + i
                draw = sample_pool(catalog, held, native, pool, sum(b.count for b in group),
                                   seed, reserved=reserved if shard else None, shard=shard or None)
                stats.append(stage_draw(draw, group, native, workers, f, g, checks, start, reserved))
                del draw  # Hold at most one draw's solutions in memory.
            for stream in (f, g):
                stream.flush()
                os.fsync(stream.fileno())
        plan = dict(train=train, val=val, block=block, seed=seed, catalog_classes=CLASSES,
                    tests=tests, sampling=stats if base or train > step else stats[0], numpy=np.__version__,
                    inputs=checks, classes=file_digest(job/"classes.bin"))
        if base:
            plan["base"] = base
        elif train > step:
            plan["draw_rows"] = step
        plan["id"] = digest(encode(plan))
        publish(job/"plan.json", encode(plan))


def verify(folder, root, native, workers, *, extend=None):
    plan, blocks = load_plan(folder)
    held, tests = external(root)
    if tests != plan["tests"]:
        raise ValueError("The external tests changed")
    if ("base" in plan) != (extend is not None):
        raise ValueError("Verify the extension against its original --extend dataset")
    if extend is not None or "draw_rows" in plan:
        from .isolation import verify_shards
        runs = {}
        if extend is not None:
            _, runs, base = assemble.verify_dataset(extend)
            if base != plan["base"]:
                raise ValueError("Wrong base release for extension")
        return verify_shards(folder, plan, blocks, extend, runs, held, native, workers)
    n = plan["train"]+plan["val"]
    path = folder/"classes.bin"
    if path.stat().st_size != 8*n or file_digest(path) != plan["classes"]:
        raise ValueError("Bad class ID file")
    ids = np.fromfile(path, dtype="<u8")
    ids.sort()
    if ids[-1] >= CLASSES or np.any(ids[1:] == ids[:-1]):
        raise ValueError("Invalid or repeated class ID across splits")
    del ids

    # Also check the actual answers, independently of their claimed catalog IDs.
    tags = np.empty(n, "<u8")

    def examine(b):
        codes = np.frombuffer(read_input(folder, plan, b), "u1").reshape(b.count, CODE_BYTES)
        boards = native.decode(codes)
        keys = signatures(boards)
        for i in held.candidates(keys):
            if held.contains(keys[i], boards[i]):
                raise ValueError(f"External test solution in {b.split} row {b.start+i}")
        tags[b.offset:b.offset+b.count] = keys

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(examine, blocks):
            pass
    order = tags.argsort()
    sorted_tags = tags[order]
    matches = np.flatnonzero(sorted_tags[1:] == sorted_tags[:-1])
    # Distinct classes can share an invariant. Only canonical keys prove equality.
    if len(matches):
        codes = np.memmap(folder/"inputs.bin", mode="r", dtype="u1", shape=(n, CODE_BYTES))
        rows = order[np.union1d(matches, matches+1)]
        keys = solution_keys(native.decode(codes[rows]))
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Repeated solution class across the two splits")
    audit = dict(plan=plan["id"], distinct=n, external_rows=len(held.solutions),
                 equal_signatures=len(matches), blocks=len(blocks))
    publish(folder/"verified.json", encode(audit))
    print(f"Verified {audit}", flush=True)
    return audit

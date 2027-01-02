"""Check a billion solution classes without sorting a billion in-memory rows."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .native import solution_keys, signatures
from .blocks import BLOCK, CODE_BYTES, encode, publish, read_input
from .sample import ReservedClasses, ordered_blocks


def verify_ids(folder, plan):
    """Check the recovered prefix, the full sequence and uniqueness independently."""
    reserved = ReservedClasses()
    checksum = sha256()
    segments = [(plan["train"] + plan["val"], plan["classes"])]
    if "base" in plan:
        base = plan["base"]
        segments.insert(0, (base["train"] + base["val"], base["classes"]))
    with (folder/"classes.bin").open("rb") as stream:
        for count, expected in segments:
            while count:
                ids = np.fromfile(stream, "<u8", min(2**21, count))
                if not len(ids):
                    raise ValueError("Incomplete class ID file")
                checksum.update(ids)
                ids.sort()  # Keep writes to the catalog bitmap local.
                reserved.add(ids)
                count -= len(ids)
            if checksum.hexdigest() != expected:
                raise ValueError("Wrong class ID digest")
        if stream.read(1):
            raise ValueError("Extra class IDs")
    reserved.check()
    return reserved.count


def solution_chunks(parent, runs, folder, plan, blocks):
    for split, run in runs.items():
        for name in run["sha256"]:
            if name.split("/")[-1] != "boards":
                continue
            boards = np.load(parent/split/f"{name}.npy", mmap_mode="r")
            for i in range(0, len(boards), BLOCK):
                codes = boards[i:i+BLOCK, :CODE_BYTES].copy()
                codes[:, -1] &= 31  # The remaining three bits belong to the mask.
                yield codes
    for b in blocks:
        data = read_input(folder, plan, b)
        yield np.frombuffer(data, "u1").reshape(b.count, CODE_BYTES)


# Equal signatures always land in the same bucket. Keep the 13-byte answers
# there too so resolving exact keys never needs random reads over the dataset.
TAGGED = np.dtype([("tag", "<u8"), ("code", "u1", CODE_BYTES)])
BUCKET_ROWS = 8_000_000


def check_bucket(path, native):
    records = np.fromfile(path, TAGGED)
    tags = records["tag"]
    order = tags.argsort()
    ordered = tags[order]
    matches = np.flatnonzero(ordered[1:] == ordered[:-1])
    if len(matches):
        rows = order[np.union1d(matches, matches+1)]
        keys = solution_keys(native.decode(records["code"][rows]))
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Repeated solution class in the dataset")
    return len(matches)


def verify_solutions(folder, chunks, total, held, native, workers):
    # About 168 MB per file at scale. Reclaim this scratch space before
    # generation, even if the check fails. Each thread holds one block.
    buckets = min(256, (total + BUCKET_ROWS - 1) // BUCKET_ROWS)

    def partition(codes):
        boards = native.decode(codes)
        tags = signatures(boards)
        for i in held.candidates(tags):
            if held.contains(tags[i], boards[i]):
                raise ValueError("External test solution in the combined dataset")
        index = (tags % buckets).astype("u1")
        order = index.argsort(kind="stable")
        data = np.empty(len(tags), TAGGED)
        data["tag"] = tags[order]
        data["code"] = codes[order]
        return data, np.bincount(index, minlength=buckets).cumsum()

    with TemporaryDirectory(dir=folder) as tmp:
        paths = [Path(tmp)/f"{i}.bin" for i in range(buckets)]
        seen = 0
        with ExitStack() as stack, ThreadPoolExecutor(workers) as pool:
            files = [stack.enter_context(p.open("wb")) for p in paths]
            for data, ends in ordered_blocks(pool, partition, chunks, 2*workers):
                lo = 0
                for file, hi in zip(files, ends, strict=True):
                    file.write(data[lo:hi])
                    lo = hi
                seen += len(data)
        if seen != total or sum(p.stat().st_size for p in paths) != total * TAGGED.itemsize:
            raise ValueError("Incomplete combined solution check")
        with ThreadPoolExecutor(min(workers, 4)) as pool:
            return sum(pool.map(lambda p: check_bucket(p, native), paths))


def verify_shards(folder, plan, blocks, parent, runs, held, native, workers):
    total = verify_ids(folder, plan)
    chunks = solution_chunks(parent, runs, folder, plan, blocks)
    matches = verify_solutions(folder, chunks, total, held, native, workers)
    audit = dict(plan=plan["id"], distinct=total, external_rows=len(held.solutions),
                 equal_signatures=matches, blocks=plan.get("base", {}).get("blocks", 0) + len(blocks))
    publish(folder/"verified.json", encode(audit))
    print(f"Verified {audit}", flush=True)
    return audit

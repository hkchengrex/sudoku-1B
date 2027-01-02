"""Fixed row ranges and durable, self-checking generation blocks."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np

from .selection import groups
from .worker import RECORD

TRAIN = 1_000_000_000
VAL = 65_536
BLOCK = 65_536
CODE_BYTES = 13


@dataclass(frozen=True)
class Block:
    number: int  # Job-local checkpoint and input digest
    split: str
    start: int   # Position within this job's split
    offset: int  # Global position in the mask streams
    count: int


def layout(train, val, block, *, base=None, draw_rows=None):
    """Sample one set of four shards at a time. Validation belongs to draw zero."""
    if base is not None:
        if any(type(base[k]) is not int or base[k] <= 0 for k in ("shard_rows", "train", "val")):
            raise ValueError("Invalid base split or shard size")
        step = 4 * base["shard_rows"]
        offset = base["train"] + base["val"]
        if (type(train) is not int or train <= 0 or val != 0 or base["val"] % 4
                or train % step or base["train"] % step or offset + train >= 2**32
                or type(block) is not int or block < 4 or block % 4):
            raise ValueError("Extend training by whole sets of four shards, keeping validation fixed")
    else:
        offset = 0
        step = train if draw_rows is None else draw_rows
        if any(type(n) is not int or n < 4 or n % 4 for n in (train, val, block, step)):
            raise ValueError("Use positive multiples of four for split, block and draw sizes")
        if train + val >= 2**32:
            raise ValueError("Use fewer than 2**32 rows for the sampling index")
    result = []
    for first in range(0, train, step):
        n = min(step, train - first)
        for pos in range(0, n, block):
            result.append(Block(len(result), "train", first + pos, offset + pos, min(block, n - pos)))
        offset += n
        if first == 0:
            for pos in range(0, val, block):
                result.append(Block(len(result), "val", pos, offset + pos, min(block, val - pos)))
            offset += val
    return result


def block_number(plan, block):
    """Global RNG index, counting validation blocks as well as training blocks."""
    return plan.get("base", {}).get("blocks", 0) + block.number


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for piece in iter(lambda: stream.read(2**20), b""):
            h.update(piece)
        return h.hexdigest()


def publish(path, data):
    """The final name is visible only after the complete file is flushed."""
    with NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def load_plan(folder):
    plan = json.loads((folder/"plan.json").read_bytes())
    key = plan.pop("id")
    if key != digest(encode(plan)):
        raise ValueError("Invalid plan checksum")
    plan["id"] = key
    blocks = layout(plan["train"], plan["val"], plan["block"], base=plan.get("base"),
                    draw_rows=plan.get("draw_rows"))
    if len(blocks) != len(plan["inputs"]):
        raise ValueError("Inconsistent input manifest")
    if (folder/"inputs.bin").stat().st_size != CODE_BYTES*(plan["train"]+plan["val"]):
        raise ValueError("Wrong input file size")
    return plan, blocks


def read_input(folder, plan, block):
    with (folder/"inputs.bin").open("rb") as f:
        # Extension jobs contain only the new answers, starting at byte zero.
        f.seek((block.start if "base" in plan else block.offset) * CODE_BYTES)
        data = f.read(block.count * CODE_BYTES)
    if len(data) != block.count * CODE_BYTES or digest(data) != plan["inputs"][block.number]:
        raise ValueError(f"Bad solution input for block {block.number}")
    return data


def check_records(data, block, expected):
    """Bind every ordered answer to its reserved solution, independently of the rater."""
    if len(data) != RECORD.itemsize * block.count:
        raise ValueError(f"Wrong output size for block {block.number}")
    values = np.frombuffer(data, RECORD)
    boards = values["boards"]
    codes = boards[:, :CODE_BYTES].copy()
    codes[:, -1] &= 31  # The upper three bits begin the clue mask.
    if digest(codes) != expected:
        raise ValueError(f"Wrong solution or row order in block {block.number}")
    labels = groups(values["branches"], values["ser_tenths"])
    if not np.all(np.bincount(labels, minlength=4) == block.count//4):
        raise ValueError(f"Unbalanced difficulty groups in block {block.number}")
    blanks = 81 - values["clues"].astype(int)
    totals = values["initial_candidate_total"]
    mask = np.unpackbits(boards[:, 12:], axis=1, bitorder="little")[:, 5:86]
    if (np.any((blanks < 1) | (blanks > 64)) or np.any(values["rounds"] > blanks)
            or np.any(mask.sum(axis=1) != values["clues"])
            or np.any((totals < blanks) | (totals > 9*blanks))
            or np.any(boards[:, -1] & 128) or np.any(boards[labels != 0, -1] & 64)):
        raise ValueError(f"Invalid puzzle metadata in block {block.number}")
    return values, labels


def checkpoint(folder, block):
    return folder/"blocks"/f"{block.number:06}.bin"


def commit(folder, plan, block, bundle, info, data):
    check_records(data, block, plan["inputs"][block.number])
    meta = encode(dict(plan=plan["id"], worker=bundle, number=block.number, info=info))
    body = meta + data
    path = checkpoint(folder, block)
    publish(path, sha256(body).digest() + body)


def read_block(folder, plan, block, bundle):
    raw = checkpoint(folder, block).read_bytes()
    if sha256(raw[32:]).digest() != raw[:32]:
        raise ValueError(f"Bad checkpoint checksum for block {block.number}")
    line, data = raw[32:].split(b"\n", 1)
    meta = json.loads(line)
    if (meta["plan"], meta["worker"], meta["number"]) != (plan["id"], bundle, block.number):
        raise ValueError(f"Checkpoint for a different job at block {block.number}")
    values, labels = check_records(data, block, plan["inputs"][block.number])
    return values, labels, meta["info"]

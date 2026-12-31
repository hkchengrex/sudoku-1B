"""Build and check Sudoku-1B datasets on a local CPU."""
import argparse
from importlib.metadata import version
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import _native
from .generation import blocks, stage
from .generation.assemble import assemble, checked_columns, verify_dataset
from .generation.audit import examine
from .generation.native import Native
from .generation.worker import generate_block


def generate(solutions, *, seed=20270107, offset=0, workers=4):
    """Create one balanced block from N supplied solved grids.

    Inputs must be distinct classes, in the desired orientation. Return a packed
    record array and difficulty labels in input order. Infeasible quotas raise
    ValueError. Use a few thousand solutions or more for reliable balancing.
    """
    solutions = np.ascontiguousarray(solutions)
    if (solutions.dtype != np.uint8 or solutions.ndim != 2 or solutions.shape[1] != 81
            or not len(solutions) or len(solutions) % 4 or offset < 0):
        raise ValueError("Expected a positive multiple of four uint8 solutions of length 81")
    from .generation.native import solution_keys

    if len(np.unique(solution_keys(solutions))) != len(solutions):
        raise ValueError("Repeated solution class")
    with ThreadPoolExecutor(workers) as pool:
        records, labels, _ = generate_block(Native(), pool, solutions, seed, offset)
        return records, labels


def replay(root, workers=4):
    """Regenerate validation from the stored answers without the catalog."""
    dataset = json.loads((root / "dataset.json").read_bytes())
    raw = (root / "val/run.json").read_bytes()
    if blocks.digest(raw) != dataset["manifests"]["val"]:
        raise ValueError("Wrong validation manifest")
    run = json.loads(raw)
    if (run["split"] != "val" or run["count"] != dataset["val"]
            or run["seed"] != dataset["seed"] or run["block"] != dataset["block"]):
        raise ValueError("Inconsistent validation metadata")
    arrays = checked_columns(root / "val", run)
    native = Native()
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, run["count"], run["block"]):
            span = slice(i, i + run["block"])
            _, solutions, _ = native.unpack(arrays["boards"][span])
            values, labels, _ = generate_block(native, pool, solutions, dataset["seed"],
                                               run["offset"] + i)
            for name in values.dtype.names:
                if not np.array_equal(values[name], arrays[name][span]):
                    raise ValueError(f"Validation replay mismatch in {name} at block offset {i}")
            for group in range(4):
                bins = arrays["bins"][group, i//4:(i+len(labels))//4]
                if not np.array_equal(bins, i + np.flatnonzero(labels == group)):
                    raise ValueError(f"Wrong validation index for group {group}")
    print(f"Reproduced all {run['count']:,} validation rows and group indices")


def worker_id():
    """Prevent mixing different executables or generation rules on resume."""
    if version("sudoku-ser") != "1.0.0":
        raise ValueError("Generation requires sudoku-ser 1.0.0")
    sources = Path(__file__).parent / "generation"
    files = [Path(__file__), *sorted(sources.glob("*.py"))]
    identity = {p.name: blocks.file_digest(p) for p in files}
    identity.update(native=blocks.file_digest(Path(_native.__file__)), numpy=np.__version__,
                    scorer=version("sudoku-ser"))
    return blocks.digest(blocks.encode(identity))


def build(job, out, exclusions, workers, *, catalog=None, train=None, val=None, block=None,
          seed=None, extend=None, resume=False):
    """Stage class IDs, check isolation, then generate, audit and write each split."""
    worker = worker_id()
    native = Native()
    if workers < 1:
        raise ValueError("Use at least one worker")
    if resume:
        if any(x is not None for x in (catalog, train, val, block, seed)):
            raise ValueError("Resume inherits the staged answers, counts, block size and seed")
    else:
        if catalog is None or train is None:
            raise ValueError("Supply --catalog and --train for a new job")
        if out.exists():
            raise FileExistsError("Choose a new output directory")
        stage.stage(job, catalog, exclusions, native, workers, seed, train, val, block, extend=extend)
    plan, items = blocks.load_plan(job)
    if plan["numpy"] != np.__version__:
        raise ValueError("Use the same NumPy version as staging")
    stage.verify(job, exclusions, native, workers, extend=extend)
    (job / "blocks").mkdir(exist_ok=True)
    checked = sampled = 0
    with ThreadPoolExecutor(workers) as pool:
        for b in items:
            if blocks.checkpoint(job, b).exists():
                _, _, info = blocks.read_block(job, plan, b, worker)
            else:
                data = blocks.read_input(job, plan, b)
                codes = np.frombuffer(data, "u1").reshape(b.count, blocks.CODE_BYTES)
                solutions = native.decode(codes)
                values, labels, info = generate_block(native, pool, solutions, plan["seed"], b.offset)
                info["audited"] = examine(native, pool, values, labels, plan["seed"],
                                          blocks.block_number(plan, b), full=b.split == "val")
                blocks.commit(job, plan, b, worker, info, values.tobytes())
            if b.split == "train":
                checked += b.count
                sampled += info["audited"]
            print(f"Block {b.number + 1}/{len(items)} verified", flush=True)
    audit = dict(plan=plan["id"], worker=worker, unique_solutions_and_counts=checked,
                 minimality_and_ser_sample=sampled)
    blocks.publish(job / "training-audit.json", blocks.encode(audit))
    assemble(job, out, worker, extend=extend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("verify", "check all manifests, checksums and array layouts"),
        ("replay", "regenerate validation from the stored answers"),
        ("prepare", "download and verify three external test sets for exclusion"),
    ]:
        action = commands.add_parser(name, help=help_text)
        action.add_argument("folder", type=Path)
        if name == "replay":
            action.add_argument("--workers", type=int, default=4)
    run = commands.add_parser("build", help="generate a dataset locally or resume a job")
    run.add_argument("--job", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--exclusions", type=Path, required=True)
    run.add_argument("--catalog", type=Path, help="folder containing band001.sud to band416.sud")
    run.add_argument("--train", type=int, help="total rows including any existing training shards")
    run.add_argument("--val", type=int, help="validation rows (default 65536)")
    run.add_argument("--seed", type=int, help="draw seed (default 20270107)")
    run.add_argument("--block", type=int, help="rows per generation block (default 65536)")
    run.add_argument("--extend", type=Path, help="existing dataset to extend with new training shards")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--resume", action="store_true", help="use the input plan saved in --job")
    args = parser.parse_args()
    command = vars(args).pop("command")
    if command == "verify":
        verify_dataset(args.folder)
    elif command == "replay":
        replay(args.folder, args.workers)
    elif command == "prepare":
        from .generation.exclusions import prepare
        prepare(args.folder)
    else:
        build(**vars(args))


if __name__ == "__main__":
    main()

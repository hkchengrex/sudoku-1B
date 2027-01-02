"""Materialize the compact NumPy columns, then compare every row to its checkpoint."""
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .blocks import block_number, checkpoint, digest, encode, file_digest, load_plan, publish, read_block
from .worker import RECORD


TRAIN_ORDER = "shuffled_within_blocks"
SHARD_ROWS = 25_000_000  # Per group, with one shard per group in each draw.


def training_order(seed, number, count):
    """Map each stored training row to its position before the final shuffle."""
    # Stream 28 is independent of the catalog draw, masks and audit sample.
    stream = np.random.SeedSequence(seed, spawn_key=(28, number))
    return np.random.Generator(np.random.PCG64(stream)).permutation(count)


def shard_layout(count, shard_rows, start=0):
    """Yield each directory and its row count, including a possible short last shard."""
    if (type(shard_rows) is not int or shard_rows <= 0 or count <= 0 or count % 4
            or start < 0 or start % (4 * shard_rows)):
        raise ValueError("Invalid training shard layout")
    for group in range(4):
        for pos in range(0, count // 4, shard_rows):
            index = (start // 4 + pos) // shard_rows
            yield f"group_{group}/{index:05d}", min(shard_rows, count // 4 - pos)


def training_columns(folder, count, shard_rows, start=0):
    arrays = {}
    for prefix, n in shard_layout(count, shard_rows, start):
        (folder/prefix).mkdir(parents=True)
        for name in RECORD.names:
            key = f"{prefix}/{name}"
            field = RECORD[name]
            arrays[key] = np.lib.format.open_memmap(
                folder/f"{key}.npy", "w+", field.base, (n, *field.shape))
    return arrays


def training_slices(start, values, labels, shard_rows):
    """Partition a shuffled block, preserving order within each difficulty group."""
    for group in range(4):
        selected = values[labels == group]
        if len(selected) != len(values) // 4:
            raise ValueError(f"Unbalanced training block at {start}")
        lo = 0
        while lo < len(selected):
            shard, pos = divmod(start // 4 + lo, shard_rows)
            n = min(shard_rows - pos, len(selected) - lo)
            yield f"group_{group}/{shard:05d}", slice(pos, pos + n), selected[lo:lo + n]
            lo += n


def save_training_block(arrays, start, values, labels, shard_rows):
    for prefix, span, records in training_slices(start, values, labels, shard_rows):
        for name in RECORD.names:
            arrays[f"{prefix}/{name}"][span] = records[name]


def verify_training_block(arrays, start, values, labels, shard_rows):
    for prefix, span, records in training_slices(start, values, labels, shard_rows):
        for name in RECORD.names:
            key = f"{prefix}/{name}"
            if not np.array_equal(arrays[key][span], records[name]):
                raise ValueError(f"Wrong {key} in training block at {start}")


def columns(folder, count):
    layout = {
        "boards": ("u1", (count, 23)),
        "branches": ("<i4", (count,)),
        "rounds": ("u1", (count,)),
        "ser_tenths": ("u1", (count,)),
        "clues": ("u1", (count,)),
        "initial_candidate_total": ("<u2", (count,)),
        "bins": ("<u4", (4, count//4)),
    }
    return {name: np.lib.format.open_memmap(folder / f"{name}.npy", "w+", dtype, shape)
            for name, (dtype, shape) in layout.items()}


def save_block(files, start, values, labels):
    end = start + len(values)
    for name in values.dtype.names:
        files[name][start:end] = values[name]
    for i in range(4):
        files["bins"][i, start//4:end//4] = start + np.flatnonzero(labels == i)


def flush(files):
    for values in files.values():
        values.flush()
        with Path(values.filename).open("r+b") as f:
            os.fsync(f.fileno())


def materialize(folder, job, plan, blocks, bundle, previous=None):
    split = blocks[0].split
    count = plan[split]
    base = plan.get("base", {})
    start = base.get("train", 0)
    size = base.get("shard_rows", SHARD_ROWS)
    folder.mkdir(exist_ok=previous is not None)
    arrays = (training_columns(folder, count, size, start) if split == "train"
              else columns(folder, count))
    picks = np.zeros(3, np.int64)
    eligible = np.zeros(4, np.int64)
    candidates = 0
    for b in blocks:
        values, labels, info = read_block(job, plan, b, bundle)
        # A random permutation restricted to disjoint groups gives each
        # group an independent random order after quota assignment.
        if split == "train":
            order = training_order(plan["seed"], block_number(plan, b), b.count)
            save_training_block(arrays, start + b.start, values[order], labels[order], size)
        else:
            save_block(arrays, b.start, values, labels)
        picks += info["picks"]
        eligible += info["eligible"]
        candidates += info["candidates"]
    flush(arrays)
    run = dict(split=split, plan=plan["id"], worker=bundle, seed=plan["seed"],
               offset=blocks[0].offset, count=count, block=plan["block"], quotas=[count//4]*4,
               picks=picks.tolist(), eligible=eligible.tolist(), candidates=candidates,
               payload_bytes=sum(a.nbytes for a in arrays.values()),
               sha256={k: file_digest(folder/f"{k}.npy") for k in arrays})
    if split == "train":
        run["order"] = TRAIN_ORDER
        run["shard_rows"] = size
    if previous is not None:
        # Keep the original identity for readers of both splits. Each generation
        # job has its own provenance and replay totals in the training manifest.
        fields = ("plan", "worker", "count", "offset", "picks", "eligible", "candidates")
        first = {k: previous[k] for k in fields}
        extra = {k: run[k] for k in fields}
        total = start + count
        run = dict(previous, count=total, quotas=[total // 4] * 4,
                   segments=[*previous.get("segments", [first]), extra],
                   sha256=previous["sha256"] | run["sha256"],
                   payload_bytes=previous["payload_bytes"] + run["payload_bytes"],
                   candidates=previous["candidates"] + candidates,
                   picks=(picks + previous["picks"]).tolist(),
                   eligible=(eligible + previous["eligible"]).tolist())
    publish(folder/"run.json", encode(run))


def checked_columns(folder, run):
    count = run["count"]
    if run["split"] == "train":
        if run.get("order") != TRAIN_ORDER:
            raise ValueError("Expected shuffled training groups")
        expected = {f"{prefix}/{name}": (n, name)
                    for prefix, n in shard_layout(count, run.get("shard_rows"))
                    for name in RECORD.names}
    else:
        expected = {name: (count, name) for name in (*RECORD.names, "bins")}
    if run["sha256"].keys() != expected.keys() or run["quotas"] != [count // 4] * 4:
        raise ValueError(f"Wrong column list or quotas in {folder}")
    arrays = {}
    for key, (n, name) in expected.items():
        path = folder/f"{key}.npy"
        if file_digest(path) != run["sha256"][key]:
            raise ValueError(f"Checksum mismatch in {path}")
        a = np.load(path, mmap_mode="r")
        if name == "bins":
            shape, dtype = (4, count//4), np.dtype("<u4")
        else:
            field = RECORD[name]
            shape, dtype = (n, *field.shape), field.base
        if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
            raise ValueError(f"Wrong layout in {path}")
        arrays[key] = a
    if sum(a.nbytes for a in arrays.values()) != run["payload_bytes"]:
        raise ValueError(f"Wrong payload size in {folder}")
    return arrays


def release_info(raw, dataset, train):
    """Identify the exact release, including all of its previous draws."""
    size, block = train["shard_rows"], dataset["block"]
    extra = dataset.get("extensions", [])
    segments = train.get("segments", [train])
    first = segments[0]["count"]
    if (type(block) is not int or block < 4 or block % 4 or type(size) is not int or size <= 0
            or len(segments) != 1 + len(extra) or segments[0]["offset"] != 0
            or any(segments[0][k] != dataset[k] for k in ("plan", "worker"))
            or train["seed"] != dataset["seed"] or train["block"] != block):
        raise ValueError("Inconsistent generation history")
    # Every draw ends with its own (possibly short) block. A single
    # ceiling over the whole training set would shift later RNG streams.
    draw = dataset.get("draw_rows", first)
    if type(draw) is not int or not 0 < draw <= first or ("draw_rows" in dataset and draw != 4 * size):
        raise ValueError("Invalid draw size")
    full, tail = divmod(first, draw)
    blocks = full * ((draw + block - 1) // block) + (tail + block - 1) // block
    blocks += (dataset["val"] + block - 1) // block
    rows = first
    step = 4 * size
    for i, (entry, segment) in enumerate(zip(extra, segments[1:], strict=True)):
        base = entry["base"]
        if (base["train"] != rows or base["val"] != dataset["val"]
                or base["blocks"] != blocks or base["shard_rows"] != size
                or (i and base["classes"] != extra[i-1]["classes"])
                or base["original_train"] != draw or segment["offset"] != rows + dataset["val"]
                or any(segment[k] != entry[k] for k in ("plan", "worker", "count"))
                or rows % step or segment["count"] <= 0 or segment["count"] % step):
            raise ValueError("Inconsistent extension history")
        rows += segment["count"]
        blocks += segment["count"] // step * ((step + block - 1) // block)
        if (entry["verification"]["distinct"] != rows + dataset["val"]
                or entry["verification"]["blocks"] != blocks
                or entry["verification"]["plan"] != entry["plan"]):
            raise ValueError("Wrong extension verification")
    if rows != dataset["train"] or (extra and extra[-1]["classes"] != dataset["classes"]):
        raise ValueError("Wrong cumulative training size or class digest")
    if extra:
        for field in ("picks", "eligible", "candidates"):
            if not np.array_equal(np.sum([s[field] for s in segments], axis=0), train[field]):
                raise ValueError(f"Wrong combined {field} in the training manifest")
    return dict(dataset=digest(raw), classes=dataset["classes"],
                train=rows, val=dataset["val"], original_train=draw, blocks=blocks, shard_rows=size)


def read_manifests(out):
    raw = (out/"dataset.json").read_bytes()
    dataset = json.loads(raw)
    runs = {}
    for split in ("train", "val"):
        folder = out/split
        metadata = (folder/"run.json").read_bytes()
        if digest(metadata) != dataset["manifests"][split]:
            raise ValueError(f"Wrong split manifest in {folder}")
        run = json.loads(metadata)
        if (run["plan"] != dataset["plan"] or run["worker"] != dataset["worker"]
                or run["split"] != split or run["count"] != dataset[split]):
            raise ValueError(f"Wrong split in {folder}")
        runs[split] = run
    return dataset, runs, release_info(raw, dataset, runs["train"])


def verify_dataset(out):
    """Check a transferred dataset without access to the staging directory."""
    dataset, runs, base = read_manifests(out)
    for split, run in runs.items():
        checked_columns(out/split, run)
        print(f"Verified {split} checksums and array layouts", flush=True)
    return dataset, runs, base


def verify_split(folder, job, plan, blocks, bundle):
    run = json.loads((folder/"run.json").read_bytes())
    split = blocks[0].split
    base = plan.get("base", {})
    start = base.get("train", 0)
    count = start + plan[split]
    segment = run["segments"][-1] if base else run
    if (segment["plan"] != plan["id"] or segment["worker"] != bundle or run["split"] != split
            or segment["count"] != plan[split]
            or run["count"] != count or run["quotas"] != [count//4]*4
            or run["seed"] != plan["seed"] or segment["offset"] != blocks[0].offset
            or run.get("shard_rows") != (base.get("shard_rows", SHARD_ROWS) if split == "train" else None)
            or run["block"] != plan["block"]):
        raise ValueError(f"Wrong output manifest in {folder}")
    arrays = checked_columns(folder, run)
    for b in blocks:
        values, labels, _ = read_block(job, plan, b, bundle)
        end = b.start+b.count
        if split == "train":
            order = training_order(plan["seed"], block_number(plan, b), b.count)
            verify_training_block(arrays, start + b.start, values[order], labels[order], run["shard_rows"])
            continue
        for name in RECORD.names:
            if not np.array_equal(values[name], arrays[name][b.start:end]):
                raise ValueError(f"Wrong {name} in block {b.number}")
        for i in range(4):
            want = b.start + np.flatnonzero(labels == i)
            if not np.array_equal(want, arrays["bins"][i, b.start//4:end//4]):
                raise ValueError(f"Wrong bin index in block {b.number}")
    print(f"Verified {count:,} {split} records, {count//4:,} in each group", flush=True)


def job_metadata(job, plan, bundle, audit):
    info = dict(plan=plan["id"], worker=bundle, sampling=plan["sampling"],
                staging_numpy=plan["numpy"], classes=plan["classes"], verification=audit)
    if "draw_rows" in plan:
        info["draw_rows"] = plan["draw_rows"]
    info["scorer"] = dict(repository="https://github.com/hkchengrex/sudoku-ser", version="1.0.0")
    if (job/"training-audit.json").is_file():
        training = json.loads((job/"training-audit.json").read_bytes())
        if (training["plan"] != plan["id"] or training["worker"] != bundle
                or training["unique_solutions_and_counts"] != plan["train"]):
            raise ValueError("Training audit does not match these splits")
        info["training_audit"] = training
    return info


def assemble_extension(job, out, parent, plan, blocks, bundle, audit):
    """Build a new local snapshot atomically, sharing the immutable files on disk."""
    dataset, runs, base = verify_dataset(parent)
    if base != plan["base"] or dataset["tests"] != plan["tests"]:
        raise ValueError("Wrong base release for extension")
    if out.resolve().is_relative_to(parent.resolve()):
        raise ValueError("Use a new output directory outside the base release on the same volume")
    if audit["distinct"] != base["train"] + base["val"] + plan["train"]:
        raise ValueError("Missing combined solution check")

    def check_snapshot(path):
        result, current, _ = read_manifests(path)
        if (not result.get("extensions") or result["extensions"][-1]["plan"] != plan["id"]
                or result["extensions"][-1]["base"] != base or result["classes"] != plan["classes"]
                or result["manifests"]["val"] != dataset["manifests"]["val"]
                or not runs["train"]["sha256"].items() <= current["train"]["sha256"].items()):
            raise ValueError("Existing output belongs to a different extension")
        checked_columns(path/"val", current["val"])
        # This verifies every training checksum, then replays just the new blocks.
        verify_split(path/"train", job, plan, blocks, bundle)

    if out.exists():
        if not (out/"dataset.json").is_file():
            raise FileExistsError(f"Use a new directory for the extension, {out} already exists")
        check_snapshot(out)
        return
    missing = sum(not checkpoint(job, b).is_file() for b in blocks)
    if missing:
        raise ValueError(f"Still missing {missing} train blocks")
    entry = dict(job_metadata(job, plan, bundle, audit), base=base, count=plan["train"])
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        working = Path(tmp)/"snapshot"
        for name, run in runs.items():
            for key in run["sha256"]:
                target = working/name/f"{key}.npy"
                target.parent.mkdir(exist_ok=True, parents=True)
                try:
                    target.hardlink_to((parent/name/f"{key}.npy").resolve(strict=True))
                except OSError as exc:
                    exc.add_note("The output must support hard links to the base on the same volume.")
                    raise
        publish(working/"val"/"run.json", (parent/"val"/"run.json").read_bytes())
        materialize(working/"train", job, plan, blocks, bundle, runs["train"])
        result = dict(dataset, train=base["train"] + plan["train"], classes=plan["classes"],
                      extensions=[*dataset.get("extensions", []), entry],
                      manifests=dict(dataset["manifests"], train=file_digest(working/"train"/"run.json")))
        publish(working/"dataset.json", encode(result))
        check_snapshot(working)
        working.rename(out)


def assemble(job, out, bundle, *, extend=None):
    plan, blocks = load_plan(job)
    audit = json.loads((job/"verified.json").read_bytes())
    if audit["plan"] != plan["id"]:
        raise ValueError("Input plan or external tests changed")
    if "base" in plan or extend is not None:
        if "base" not in plan or extend is None:
            raise ValueError("An extension requires its original --extend dataset")
        return assemble_extension(job, out, extend, plan, blocks, bundle, audit)
    if (out/"dataset.json").is_file():
        previous = read_manifests(out)[0]
        if previous["plan"] != plan["id"] or previous["worker"] != bundle:
            raise FileExistsError(f"Output already contains a different dataset in {out}")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("val", "train"):
        selected = [b for b in blocks if b.split == name]
        folder = out/name
        if folder.exists():
            verify_split(folder, job, plan, selected, bundle)
            continue
        missing = sum(not checkpoint(job, b).is_file() for b in selected)
        if missing:
            raise ValueError(f"Still missing {missing} {name} blocks")
        # Keep partially written columns invisible even if the writer is interrupted.
        with TemporaryDirectory(dir=out) as tmp:
            working = Path(tmp)/name
            materialize(working, job, plan, selected, bundle)
            verify_split(working, job, plan, selected, bundle)
            working.rename(folder)
    result = dict(job_metadata(job, plan, bundle, audit), seed=plan["seed"], block=plan["block"],
                  catalog_classes=plan["catalog_classes"], tests=plan["tests"],
                  train=plan["train"], val=plan["val"], masks=16,
                  groups=["singles", "remaining SER <6.5", "remaining 6.5 <= SER <8.0",
                          "remaining SER >=8.0"],
                  manifests={s: file_digest(out/s/"run.json") for s in ("train", "val")})
    publish(out/"dataset.json", encode(result))

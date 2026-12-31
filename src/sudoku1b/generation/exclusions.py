"""Prepare just the three external test sets used for solution-class screening."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from .blocks import file_digest
from .native import analyze, signatures


# Row count, repository, revision, path and SHA-256 of the converted NumPy file.
SOURCES = {
    "extreme": (422786, "sapientinc/sudoku-extreme",
                "58942f96baeb572ca3127e2a9e9c70f330783d6b", "test.csv",
                "150ebc79f76e8971b3f43d4b668ce5b5fb6acc04b9c9ec9cd2ae0bbb003a87ea"),
    "nikoli": (100, "SakanaAI/sudoku-bench-nikoli",
               "9034906b4ec06ab1e08daf110c6b562ef72859fd", "data/test-00000-of-00001.parquet",
               "3f073de24de62fe28c281056e463d37ef20ac4648ea465acd54c6f7b46bf34e5"),
    "tiers": (2500, "aditya0chauhan/sudoku-zero-leakage-tiers",
              "ed3703a99122240c9ef1fbde96e5d8d5fc170d2a", "data/test.parquet",
              "e6092209eb7b89395e93560f1aa4fb20e77f21f5bd5c6fec64835d7c0f90d2e4"),
}


def boards(strings):
    raw = np.asarray(strings, dtype="S")
    if raw.itemsize != 81:
        raise ValueError("Expected 81 characters")
    digits = raw.view(np.uint8).reshape(-1, 81)
    digits[digits == ord(".")] = ord("0")
    digits -= ord("0")
    if digits.max() > 9:
        raise ValueError("Invalid board character")
    return digits


def convert(source, target):
    import duckdb

    with duckdb.connect() as db:
        if source.suffix == ".csv":
            rows = db.read_csv(str(source), header=True, all_varchar=True)
        else:
            rows = db.read_parquet(str(source))
        puzzle = next(k for k in ("question", "puzzle", "initial_board") if k in rows.columns)
        solution = next(k for k in ("answer", "solution") if k in rows.columns)
        columns = rows.select(f'"{puzzle}"', f'"{solution}"').fetchnumpy()
    puzzles, answers = boards(columns[puzzle]), boards(columns[solution])
    # Keep source order and the original exclusion policy.
    keep = analyze(puzzles)["solutions"] == 1
    puzzles, answers = puzzles[keep], answers[keep]
    if not len(answers) or not answers.all() or ((puzzles != 0) & (puzzles != answers)).any():
        raise ValueError("Missing or inconsistent answers in the external test set")
    signatures(answers)  # Checks each completed grid.
    data = np.stack([puzzles, answers], axis=1)
    np.save(target, data, allow_pickle=False)


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (_, repo, revision, filename, expected) in SOURCES.items():
        path = folder / f"{name}.npy"
        if path.exists():
            if file_digest(path) != expected:
                raise ValueError(f"Unexpected existing file {path}")
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
        with TemporaryDirectory(dir=folder) as tmp:
            source = Path(tmp) / filename.split("/")[-1]
            with urlopen(url, timeout=120) as response, source.open("wb") as out:
                shutil.copyfileobj(response, out)
            result = source.with_suffix(".npy")
            convert(source, result)
            if file_digest(result) != expected:
                raise ValueError(f"Exclusion checksum mismatch for {repo}")
            result.rename(path)
        print(f"Verified {path}", flush=True)

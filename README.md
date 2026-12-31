# Sudoku-1B

This repository contains the [generator](https://github.com/hkchengrex/sudoku-1B/blob/main/GENERATION.md) we used to create
[Sudoku-1B on Hugging Face](https://huggingface.co/datasets/hkchengrex/sudoku-1B)
and a [multithreaded C loader](#load-batches) for training and validation.

The loader reads **50 million puzzles per second** on a laptop CPU after
the first batch. A full pass over all 100 million training puzzles and their
solutions took **3.01 seconds**, including checksum verification and augmentation.
We measured the median of six passes on an Intel Core Ultra 7 265H (Windows)
with a warm file cache, 4 workers (default) and batches of 8,192.

## Install

```sh
python -m pip install sudoku-1b
```

Requires CPython 3.11+. To build from source, run `python -m pip install .` in the repository root.

## Load batches

```python
import sudoku1b

root = sudoku1b.download()  # 100M training puzzles and 65,536 validation puzzles
train = sudoku1b.PackedSplit(root, "train")
sampler = sudoku1b.OfflineSampler(train, seed=42)

for batch in sampler.load(batch_size=8192):
    puzzles, solutions = batch.puzzles, batch.solutions

val = sudoku1b.PackedSplit(root, "val").validation()
```

Use `sudoku1b.download(split="val")` for validation alone (2.36 MB).
Use `sudoku1b.download("data")` to save files in `data/` instead of the Hugging Face cache.
If you already have the dataset, set `root` to its folder.

Each batch contains two `uint8` NumPy arrays of shape `(N, 81)`. Zero marks a blank.
The loader applies the same random symmetry to each training puzzle and its
solution unless you pass `augment=False`. All 65,536 validation puzzles stay fixed.

Use `weights` to mix the four [difficulty groups](https://huggingface.co/datasets/hkchengrex/sudoku-1B#choosing-a-difficulty).
For example, `(0, 0, 0, 1)` loads only the hardest 25 million puzzles.

## Generate puzzles

Pass solved boards to `sudoku1b.generate_puzzles(answers, seed=42)`.
See the [generation guide](https://github.com/hkchengrex/sudoku-1B/blob/main/GENERATION.md)
for input requirements and instructions to reproduce the dataset.

[MIT license](https://github.com/hkchengrex/sudoku-1B/blob/main/LICENSE)

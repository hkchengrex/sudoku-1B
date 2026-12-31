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

[PyPI](https://pypi.org/project/sudoku-1b/) provides prebuilt wheels for CPython 3.11+
on Linux x86-64, Windows x64 and Apple Silicon.

```sh
python -m pip install sudoku-1b
```

To build from source, run `python -m pip install .` in the repository root.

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

`download()` saves the [`100m` release](https://huggingface.co/datasets/hkchengrex/sudoku-1B/tree/100m)
in the local Hugging Face cache. Pass `split="val"` for validation alone (2.36 MB).
If you already have the files, set `root` to their folder.

Each batch contains two `uint8` NumPy arrays of shape `(N, 81)`. Zero marks a blank.
The loader applies the same random symmetry to each training puzzle and its
solution unless you pass `augment=False`. All 65,536 validation puzzles stay fixed.

Use `weights` to mix the four [difficulty groups](https://huggingface.co/datasets/hkchengrex/sudoku-1B#choosing-a-difficulty).
For example, `(0, 0, 0, 1)` loads only the hardest 25 million puzzles.

## Generate puzzles

To try the generator, use solved grids from the training split above.

```python
answers = next(sampler.load(batch_size=4096, count=4096)).solutions
records, groups = sudoku1b.generate_puzzles(answers, seed=42)
puzzle, solution = sudoku1b.decode(records["boards"][0])
```

The [generation guide](https://github.com/hkchengrex/sudoku-1B/blob/main/GENERATION.md)
shows how to use your own grids or reproduce the dataset.

[MIT license](https://github.com/hkchengrex/sudoku-1B/blob/main/LICENSE)

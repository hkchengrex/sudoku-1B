# Sudoku-1B

[Sudoku-1B](https://huggingface.co/datasets/hkchengrex/sudoku-1B) contains
**1 billion training puzzles** and **65,536 validation puzzles**, all with solutions.
This package includes the [generator](https://github.com/hkchengrex/sudoku-1B/blob/main/GENERATION.md)
and a [multithreaded C loader](#load-batches).

The loader reached **50 million puzzles per second** after the first batch
on an Intel Core Ultra 7 265H laptop running Windows. We used a warm file
cache, four workers and batches of 8,192.

## Install

[PyPI](https://pypi.org/project/sudoku-1b/) provides prebuilt wheels for CPython 3.11+
on Linux x86-64, Windows x64 and Apple Silicon.

```sh
python -m pip install --upgrade sudoku-1b
```

To build from source, run `python -m pip install .` in the repository root.

## Load batches

`download()` saves the [full dataset](https://huggingface.co/datasets/hkchengrex/sudoku-1B/tree/1b)
in the Hugging Face cache (32 GB). To try the loader on a small download,
use `sudoku1b.download(split="val")` (2.36 MB) and open the validation split.
If you already have the files, set `root` to their folder.

```python
import sudoku1b

root = sudoku1b.download()
train = sudoku1b.PackedSplit(root, "train")
sampler = sudoku1b.OfflineSampler(train, seed=42)

for batch in sampler.load(batch_size=8192):
    puzzles, solutions = batch.puzzles, batch.solutions

val = sudoku1b.PackedSplit(root, "val").validation()
```

Each batch contains two `uint8` NumPy arrays of shape `(N, 81)`. Zero marks a blank.
The loader applies the same random symmetry to each training puzzle and its
solution unless you pass `augment=False`. All 65,536 validation puzzles stay fixed.

The four [difficulty groups](https://huggingface.co/datasets/hkchengrex/sudoku-1B#choosing-a-difficulty)
have 250 million training puzzles each. The sampler reads each group in
order and stops when one runs out. By default, it takes equal numbers from
all four groups for one pass over a billion puzzles. Pass
`weights=(0, 0, 0, 1)` to `OfflineSampler` to use only the hardest group.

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

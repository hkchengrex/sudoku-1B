# Sudoku-1B

This repository contains the [generator](GENERATION.md) we used to create
[Sudoku-1B on Hugging Face](https://huggingface.co/datasets/hkchengrex/sudoku-1B)
and a [multithreaded C loader](#load-batches) for training and validation.

The loader reads **50 million puzzles per second** on a laptop CPU after
the first batch. A full pass over all 100 million training puzzles and their
solutions took **3.01 seconds**, including checksum verification and augmentation.[^speed]

## Load batches

Install from the repository root with Python 3.11+ and GCC or Clang.
On Windows x64, the build uses Zig automatically.

```sh
python -m pip install . huggingface_hub
hf download hkchengrex/sudoku-1B --repo-type dataset --local-dir data
```

```python
from sudoku1b import OfflineSampler, PackedSplit

train = PackedSplit("data", "train")
sampler = OfflineSampler(train, seed=42, weights=(1, 1, 1, 1))

for batch in sampler.load(batch_size=8192):
    puzzles, solutions = batch.puzzles, batch.solutions

val = PackedSplit("data", "val").validation()
```

Each batch contains two `uint8` NumPy arrays of shape `(N, 81)`. Zero marks a blank.
The loader applies the same random symmetry to each training puzzle and its
solution unless you pass `augment=False`. All 65,536 validation puzzles stay fixed.

Use `weights` to mix the four [difficulty groups](https://huggingface.co/datasets/hkchengrex/sudoku-1B#choosing-a-difficulty).
For example, `(0, 0, 0, 1)` loads only the hardest 25 million puzzles.

[MIT license](LICENSE)

[^speed]: Median of six passes on an Intel Core Ultra 7 265H (Windows), with a warm file cache, 4 workers (default) and batches of 8,192.

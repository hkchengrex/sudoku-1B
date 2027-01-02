# Generate Sudoku-1B

The [dataset notes](https://huggingface.co/datasets/hkchengrex/sudoku-1B/blob/main/GENERATION.md)
describe sampling, scoring and verification.

## Try your own solutions

```sh
python -m pip install --upgrade sudoku-1b
```

```python
import numpy as np
import sudoku1b

answers = np.load("solutions.npy")
records, groups = sudoku1b.generate_puzzles(answers, seed=42, workers=4)
puzzle, solution = sudoku1b.decode(records["boards"][0])
```

Use a `uint8` array of shape `(N, 81)` with one solved grid per symmetry class.
Choose a multiple of four, preferably several thousand grids.

The generator returns one packed puzzle per grid in input order.
It raises `ValueError` if it cannot fill all four difficulty groups equally.

To reproduce all 65,536 validation puzzles, download them into `data/`
and rerun generation from the stored answers. This checks every column and group index.

```sh
python -c "import sudoku1b; sudoku1b.download('data', split='val')"
python -m sudoku1b.generate replay data
```

## Build from the catalog

Download `sudoku-catalog-v1.tar.xz` from Sebastian Raaphorst’s
[Sudoku catalog](https://doi.org/10.5281/zenodo.25162190) ([CC0](https://github.com/sraaphorst/sudoku-generation#license)).
Verify the archive’s SHA-256 before extracting it.

```text
716fcaa3c04694abe80d1684df178da22c2b2ea000427390f31fa56346aee993
```

Point `--catalog` to the folder containing `band001.sud` through `band416.sud`.
The `prepare` command downloads [three test sets](src/sudoku1b/generation/exclusions.py)
so the generator can exclude their solution classes.

```sh
python -m pip install "sudoku-1b[prepare]>=0.2.0"
python -m sudoku1b.generate prepare data/exclusions
```

### Reproduce Sudoku-1B

The default build creates 1 billion training puzzles and 65,536 validation
puzzles. Use new job and output directories. Allow about 100 GB of free disk
space for the catalog, working files, checkpoints and output. The generator
samples one shard per difficulty group at a time and checks that no two
splits share a solution class.

```sh
python -m sudoku1b.generate build --catalog sudoku-catalog-v1/catalog \
    --exclusions data/exclusions --job jobs/sudoku --out data/sudoku
python -m sudoku1b.generate verify data/sudoku
```

The defaults use seed `20270107`, blocks of 65,536 puzzles and
[sudoku-ser 1.0.0](https://github.com/hkchengrex/sudoku-ser/tree/976999bd6ca141b7c8b65f2815617d20e3afe0a7).
Compare `classes` in `dataset.json` and `sha256` in each split's `run.json`
with the [published files](https://huggingface.co/datasets/hkchengrex/sudoku-1B/tree/1b).
The build and manifest hashes depend on the installed code and binary.

### Try a smaller build

Set `--train` and `--val` to choose the split sizes. This example creates
65,536 puzzles per split.

```sh
python -m sudoku1b.generate build --catalog sudoku-catalog-v1/catalog \
    --exclusions data/exclusions --train 65536 --val 65536 \
    --job jobs/small --out data/small
python -m sudoku1b.generate verify data/small
```

### Resume after staging

Keep the same installation, job and output paths. You can change `--workers`.

```sh
python -m sudoku1b.generate build --resume --exclusions data/exclusions \
    --job jobs/sudoku --out data/sudoku
```

### Add training shards

Use `--extend data/sudoku` and set `--train` to the final size. Each step
adds one 25-million-row shard per group. Omit `--seed`, `--val` and `--block`.
Use new job and output directories on the same filesystem as the base dataset.
The generator hard-links existing arrays and keeps validation fixed.
Treat shared arrays as read-only. Include `--extend` when resuming.

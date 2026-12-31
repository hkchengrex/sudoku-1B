"""Download, generate and load Sudoku-1B puzzles."""
from pathlib import Path

from sudoku_decode import decode

from .generation.worker import generate_puzzles
from .loader import Batch, OfflineSampler, PackedSplit

__all__ = ["Batch", "OfflineSampler", "PackedSplit", "decode", "download", "generate_puzzles"]


def download(local_dir=None, *, split=None, revision="100m"):
    """Fetch both splits, or only 'train' or 'val', and return the dataset root.

    Defaults to the Hugging Face cache. Pass a directory to keep the files
    there instead. Use revision="main" to follow the latest dataset release.
    """
    if split not in (None, "train", "val"):
        raise ValueError("Expected train, val or None")
    from huggingface_hub import snapshot_download

    splits = ("train", "val") if split is None else (split,)
    patterns = ["dataset.json"]
    for name in splits:
        patterns.extend((f"{name}/run.json", f"{name}/*.npy"))
    return Path(snapshot_download(
        repo_id="hkchengrex/sudoku-1B", repo_type="dataset", revision=revision,
        local_dir=local_dir, allow_patterns=patterns,
    ))

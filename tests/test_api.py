"""Exercise the installed package through its public import, without a network."""
from fnmatch import fnmatchcase
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import sudoku1b
from test_loader import BOARDS


class ApiTests(unittest.TestCase):
    def test_download(self):
        paths = {"dataset.json", "train/run.json", "train/group_2/00000/boards.npy",
                 "train/group_0/00009/branches.npy", "val/run.json", "val/bins.npy",
                 "val/boards.npy", "README.md", "sudoku_decode.py", "difficulty.png"}
        with patch("huggingface_hub.snapshot_download", return_value="data") as fetch:
            for split in (None, "val", "train"):
                with self.subTest(split=split):
                    self.assertEqual(sudoku1b.download(split=split), Path("data"))
                    args = fetch.call_args.kwargs
                    self.assertEqual(args["repo_id"], "hkchengrex/sudoku-1B")
                    self.assertEqual(args["repo_type"], "dataset")
                    self.assertEqual(args["revision"], "100m")
                    self.assertIsNone(args["local_dir"])
                    matches = {p for p in paths if any(fnmatchcase(p, pattern)
                                                       for pattern in args["allow_patterns"])}
                    prefixes = ("train/", "val/") if split is None else (split + "/",)
                    self.assertEqual(matches, {"dataset.json"} | {p for p in paths if p.startswith(prefixes)})
            sudoku1b.download("data", revision="main")
            self.assertEqual(fetch.call_args.kwargs["local_dir"], "data")
            self.assertEqual(fetch.call_args.kwargs["revision"], "main")
            with self.assertRaises(ValueError):
                sudoku1b.download(split="test")
            self.assertEqual(fetch.call_count, 4)

    def test_generate_puzzles(self):
        answers = np.array([sudoku1b.decode(b)[1].ravel() for b in BOARDS])
        records, groups = sudoku1b.generate_puzzles(answers, seed=4)
        np.testing.assert_array_equal(np.bincount(groups), [4] * 4)
        for record, answer in zip(records, answers):
            puzzle, solution = sudoku1b.decode(record["boards"])
            np.testing.assert_array_equal(solution.ravel(), answer)
            self.assertEqual(np.count_nonzero(puzzle), record["clues"])
            self.assertTrue(np.all((puzzle == 0) | (puzzle == solution)))

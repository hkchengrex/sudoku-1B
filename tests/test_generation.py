"""Generation tests with a single artificial catalog record and 16 packed grids."""
from contextlib import redirect_stdout
from io import StringIO
from importlib.util import find_spec
import itertools
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_array_equal

from sudoku1b import PackedSplit
from sudoku1b.generate import build, generate, replay
from sudoku1b.generation import assemble, blocks, sample, stage
from sudoku1b.generation.assemble import verify_dataset
from sudoku1b.generation.native import CANDIDATE, Native, solution_keys
from sudoku1b.generation.sample import CLASSES, draw_ids
from sudoku1b.generation.selection import groups, retain_first
from sudoku1b.generation.worker import RECORD, mask_seeds, score
from test_loader import BOARDS


class SamplingTests(unittest.TestCase):
    def test_distinct_ids_and_retry(self):
        rng = Mock()
        # Deliberate collisions force a top-up. Include a class above 2**32.
        rng.integers.side_effect = [np.arange(68, dtype="u8") // 2,
                                    np.arange(CLASSES-34, CLASSES, dtype="u8")]
        ids, draws = draw_ids(4, rng)
        self.assertEqual(draws, 102)
        self.assertEqual(len(ids), 68)
        self.assertTrue(np.all(ids[1:] > ids[:-1]))
        self.assertEqual(ids[-1], CLASSES-1)

    def test_seed_streams_across_blocks(self):
        seed = 721
        actual = np.vstack([mask_seeds(seed, 0, 13), mask_seeds(seed, 13, 8)])
        reference = [np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(i,))).random_raw(21)
                     for i in (1, *range(12, 27))]
        assert_array_equal(actual, np.array(reference).T)

    def test_boundaries(self):
        branches = np.array([0, 0, 1, 1, 2, 9])
        tenths = np.array([15, 42, 64, 65, 79, 80])
        assert_array_equal(groups(branches, tenths), [0, 0, 1, 2, 2, 3])
        for invalid in (0, 200, 255):
            with self.assertRaises(ValueError):
                groups(np.array([0]), np.array([invalid], "u1"))

    def test_optimal_assignment(self):
        # Check the best possible retention independently by brute force.
        rng = np.random.default_rng(212)
        picks = np.array(list(itertools.product(range(3), repeat=8)))
        cost = np.count_nonzero(picks, axis=1)
        for _ in range(16):
            choices = rng.integers(4, size=(8, 3))
            assignments = choices[np.arange(8), picks]
            feasible = np.all(np.sort(assignments, axis=1) == np.repeat(np.arange(4), 2), axis=1)
            if not np.any(feasible):
                with self.assertRaises(ValueError):
                    retain_first(choices)
                continue
            selected, bins = retain_first(choices)
            assert_array_equal(bins, choices[np.arange(8), selected])
            assert_array_equal(np.bincount(bins), [2]*4)
            self.assertEqual(np.count_nonzero(selected), cost[feasible].min())

    def test_route_via_full_bin(self):
        choices = np.array([[0, 1, 1], [0, 0, 0], [1, 2, 2], [2, 3, 3]])
        picks, labels = retain_first(choices)
        assert_array_equal(picks, [1, 0, 1, 1])
        assert_array_equal(labels, [1, 0, 2, 3])
        with self.assertRaisesRegex(ValueError, "quotas"):
            retain_first(np.zeros_like(choices))


class ScoringTests(unittest.TestCase):
    def test_repeated_choices_scored_once(self):
        candidates = np.zeros((4, 3), CANDIDATE)
        candidates["puzzle"][:, :, 0] = [[1, 1, 1], [2, 3, 2], [4, 4, 5], [6, 7, 7]]
        native = Mock()
        native.ratings.return_value = np.array([12, 42, 75, 62, 94, 90, 66])
        ratings, n = score(native, candidates, None)
        self.assertEqual(n, 7)
        native.ratings.assert_called_once()
        assert_array_equal(native.ratings.call_args.args[0][:, 0], np.arange(1, 8))
        assert_array_equal(ratings, [[12, 12, 12], [42, 75, 42], [62, 62, 94], [90, 66, 66]])

    def test_unavailable_score_is_never_a_training_label(self):
        native = Mock()
        for value in (-9, -6, 0, 200, 255):
            native.ratings.return_value = np.array([value])
            with self.assertRaises(ValueError):
                score(native, np.zeros((1, 3), CANDIDATE), None)

    def test_layout(self):
        self.assertEqual(RECORD.itemsize, 32)
        self.assertEqual(CANDIDATE.itemsize, 88)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.native = Native()

    def test_catalog_rank_zero(self):
        # One block containing the first record of band 1, with both ranks zero.
        top = b"123456789456789123789123456"
        header = struct.pack("<8sIIQ27s13x", b"SUDCAT1\n", 1, 1, 1, top)
        index = struct.pack("<QQII", 88, 0, 0, 1)
        answer = top + b"214365897365897214897214365531642978642978531978531642"
        out = np.empty((1, 81), "u1")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "band001.sud"
            path.write_bytes(header + index + bytes([0, 1, 0]))
            self.native.extract(path, np.array([0], "<u8"), out)
            assert_array_equal(out[0], np.frombuffer(answer, "u1")-48)
            with self.assertRaises(RuntimeError):
                self.native.extract(path, np.array([1], "<u8"), out)

    @unittest.skipUnless(find_spec("duckdb"), "optional exclusion conversion")
    def test_prepare_exclusions(self):
        import duckdb
        from sudoku1b.generation.exclusions import convert

        puzzles, answers, _ = self.native.unpack(BOARDS[:2])
        rows = [("".join(map(str, p)), "".join(map(str, s))) for p, s in zip(puzzles, answers)]
        rows.insert(1, ("0"*81, rows[0][1]))  # Ambiguous, so it must be skipped.
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "test.csv"
            csv.write_text("puzzle,solution\n" + "".join(f"{p},{s}\n" for p, s in rows))
            parquet = csv.with_suffix(".parquet")
            with duckdb.connect() as db:
                db.read_csv(str(csv), header=True, all_varchar=True).write_parquet(str(parquet))
            for source in (csv, parquet):
                target = csv.with_suffix(".npy")
                convert(source, target)
                assert_array_equal(np.load(target), np.stack([puzzles, answers], axis=1))

    def test_repeated_classes(self):
        answers = self.native.unpack(BOARDS)[1]
        answers[1] = 10 - answers[0]
        held = stage.HeldOut(answers[:1])
        self.assertTrue(held.contains(held.tags[0], answers[1]))
        with self.assertRaisesRegex(ValueError, "Repeated solution"):
            generate(answers)

    def test_layout(self):
        step = 4 * assemble.SHARD_ROWS
        self.assertEqual(blocks.TRAIN, 1_000_000_000)
        items = blocks.layout(blocks.TRAIN, blocks.VAL, blocks.BLOCK, draw_rows=step)
        self.assertEqual(len(items), 15261)
        self.assertEqual(items[1526], blocks.Block(1526, "val", 0, step, 65536))
        self.assertEqual(sum(b.count for b in items if b.split == "train"), blocks.TRAIN)
        self.assertEqual(sum(b.count == 57600 for b in items), 10)
        self.assertEqual(items[-1].offset + items[-1].count, blocks.TRAIN + blocks.VAL)
        base = dict(train=step, val=blocks.VAL, shard_rows=assemble.SHARD_ROWS)
        extra = blocks.layout(blocks.TRAIN - step, 0, blocks.BLOCK, base=base)
        for b, part in zip(items[1527:], extra, strict=True):
            self.assertEqual(b, blocks.Block(1527 + part.number, "train", step + part.start,
                                             part.offset, part.count))
        with self.assertRaises(ValueError):
            blocks.layout(8, 0, 65536, base=base)

    def test_multi_draw_matches_separate_batches(self):
        # Three draws of four rows, plus one validation block. Keep the
        # actual RNG streams, native scoring, isolation checks and shuffle.
        answers = self.native.unpack(BOARDS)[1]
        held = stage.HeldOut(np.empty((0, 81), np.uint8))

        def extract(native, path, ids, out):
            out[:] = answers[ids]

        def draw(count, rng, reserved):
            ids = np.arange(len(answers), dtype="<u8")
            if reserved is not None:
                ids = ids[reserved.available(ids)]
            return ids, len(answers)

        self.enterContext(patch.object(Native, "extract", extract))
        self.enterContext(patch.object(assemble, "SHARD_ROWS", 1))
        self.enterContext(patch.object(sample, "CLASSES", len(answers)))
        self.enterContext(patch.object(stage, "TRAIN", 12))
        self.enterContext(patch.object(stage, "external", return_value=(held, {})))
        self.enterContext(patch.object(sample, "catalog_index",
                                       return_value=(["band"], np.array([0, len(answers)], "<u8"))))
        self.enterContext(patch.object(sample, "draw_ids", draw))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        common = dict(catalog=root, val=4, seed=3, block=4)
        with redirect_stdout(StringIO()):
            build(root/"job", root/"all", root, 2, **common)
            build(root/"job", root/"all", root, 1, resume=True)
            replay(root/"all", workers=1)
            build(root/"a", root/"first", root, 1, train=4, **common)
            build(root/"b", root/"combined", root, 1, catalog=root, train=12, extend=root/"first")
            data, runs, info = verify_dataset(root/"all")
            ref, reference, _ = verify_dataset(root/"combined")
        self.assertEqual(info["blocks"], 4)
        self.assertEqual(data["verification"]["distinct"], 16)
        self.assertEqual(data["classes"], ref["classes"])
        for split in ("train", "val"):
            self.assertEqual(runs[split]["sha256"], reference[split]["sha256"])

    def test_build_replay_and_resume(self):
        # Only the source of the grids is stubbed. Exercise the real sampling
        # order, transformations, masks, scorer, quotas, audit and disk layout.
        answers = self.native.unpack(BOARDS)[1]
        held = stage.HeldOut(np.empty((0, 81), np.uint8))

        def extract(native, path, ids, out):
            out[:] = answers[ids]

        self.enterContext(patch.object(Native, "extract", extract))
        self.enterContext(patch.object(stage, "external", return_value=(held, {})))
        self.enterContext(patch.object(sample, "catalog_index",
                                       return_value=(["band"], np.array([0, 16], "<u8"))))
        self.enterContext(patch.object(sample, "draw_ids",
                                       return_value=(np.arange(16, dtype="<u8"), 16)))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        job, out = root / "job", root / "output"
        with redirect_stdout(StringIO()):
            build(job, out, root, 2, catalog=root, train=8, val=8, block=8, seed=4)
            result, runs, _ = verify_dataset(out)
            self.assertEqual(result["training_audit"]["minimality_and_ser_sample"], 8)
            self.assertEqual(runs["train"]["quotas"], [2]*4)
            train = PackedSplit(out, "train").read(np.arange(8))
            val = PackedSplit(out, "val").validation()
            grids = np.concatenate((train.solutions, val.solutions))
            assert_array_equal(np.sort(solution_keys(grids)), np.sort(solution_keys(answers)))
            replay(out, workers=1)
            # Resume after losing just the final checkpoint, with fewer threads.
            last = job / "blocks/000001.bin"
            expected = last.read_bytes()
            last.unlink()
            build(job, out, root, 1, resume=True)
            self.assertEqual(last.read_bytes(), expected)
            last.write_bytes(expected[:-1])
            with self.assertRaisesRegex(ValueError, "checksum"):
                build(job, out, root, 1, resume=True)

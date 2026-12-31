"""Portable checks for the finalized data path. No local dataset or cloud access needed."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from numpy.testing import assert_array_equal

from sudoku_decode import decode, training_rows
from sudoku1b.generation.native import solution_keys
from sudoku1b import OfflineSampler, PackedSplit
from sudoku1b.loader import _batch_buffer

# First four examples from each validation bin, interleaved by group. Split
# into disjoint tiny training and validation fixtures for these tests only.
BOARDS = np.frombuffer(bytes.fromhex(
    "7bc2e307b980403d826584676c208b00a44a640a201352"
    "a49ce5e407cc21d137c340e10f0504e403a24981373001"
    "31670f89d59afb3cb68908c3d3320058980a3001974500"
    "d951cb1647879d89f573d695208200e2e514c009040d2c"
    "22ad5d8c4c851df004938418190e3c00e20704aa60316c"
    "78a101977020abc6637e2e2c9842acd00b808881016601"
    "7b5110df4a7860b7f4d338bd351118430512201b249234"
    "89f6a7146185e4872c738c122e5110c1425038c0288123"
    "9b82bd2e33aa7477e60c4dc50126038564014642a31541"
    "0ef6ac4b5385950e2d9809700f0a8bccb000880443d203"
    "bc192bd0b9d593e69599ddd0d694103011910880692201"
    "69afe66ace7baa13c82a99af6c1125114309053d801004"
    "d64e30f0221fe363dfb05c309028c1604434e008854056"
    "5cd59c0e70b0e0a34a29e9b647114e40a1500e89b00828"
    "d0141c0849bf365edbb9eb0c0925c62001985ca0948808"
    "e6607f7066d2d8a0d261625f2e0094d2202461e4c90608"
), "u1").reshape(-1, 23)


def fixture(root, train_count=12):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    identity = dict(plan="plan", worker="worker")
    dataset = dict(**identity, manifests={})
    for split, boards in [("train", BOARDS[:train_count]), ("val", BOARDS[12:])]:
        folder = root / split
        folder.mkdir()
        n = dataset[split] = len(boards)
        bins = np.arange(n, dtype="<u4").reshape(-1, 4).T.copy()
        run = dict(**identity, split=split, count=n, quotas=[n//4]*4, sha256={})
        files = {"boards": boards, "bins": bins}
        if split == "train":
            # Two rows per group in the first shard, one in the second.
            run.update(order="shuffled_within_blocks", shard_rows=2)
            files = {f"group_{g}/{i:05d}/boards": boards[ids[2*i:2*i+2]]
                     for g, ids in enumerate(bins) for i in range((len(ids)+1)//2)}
        for name, array in files.items():
            path = folder / f"{name}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
            run["sha256"][name] = digest(path)
        path = folder / "run.json"
        path.write_text(json.dumps(run))
        dataset["manifests"][split] = digest(path)
    (root / "dataset.json").write_text(json.dumps(dataset))


class PackedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture(self.root)
        self.train = PackedSplit(self.root, "train")
        # Release the read-only mappings before Windows removes the directory.
        self.addCleanup(delattr, self, "train")

    def test_validation_orientation_and_groups(self):
        split = PackedSplit(self.root, "val")
        val = split.validation()
        self.assertFalse(split.boards.flags.writeable)
        self.assertFalse(split.bins.flags.writeable)
        for i, row in enumerate(BOARDS[12:]):
            p, s = decode(row)
            assert_array_equal(val.puzzles[i], p.ravel())
            assert_array_equal(val.solutions[i], s.ravel())
        assert_array_equal(val.groups, np.arange(4))
        with self.assertRaises(ValueError):
            OfflineSampler(split, seed=1)
        with self.assertRaises(ValueError):
            self.train.validation()

    def test_packed_failures(self):
        for rows in ([-1], [2**32], np.array([12], dtype="u4"), [1.5]):
            with self.assertRaises(ValueError):
                self.train.read(rows)
        with self.assertRaises(ValueError):
            self.train.read([1], out=np.zeros((2, 1, 82), "u1"))
        np.save(self.root / "val/bins.npy", np.zeros((4, 1), "u4"))
        with self.assertRaisesRegex(ValueError, "Checksum"):
            PackedSplit(self.root, "val")
        (self.root / "val/run.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest"):
            PackedSplit(self.root, "val")

    def test_packed_bit_changes_match_reference_reader(self):
        # Exercise all solution ranks, clue offsets and the reserved bit.
        # Some changes encode a different valid board. Others must be rejected.
        rows = np.repeat(BOARDS[:1], 184, axis=0)
        bits = np.arange(len(rows))
        rows[bits, bits // 8] ^= (1 << (bits % 8)).astype("u1")
        with patch.multiple(self.train, boards=rows, _count=len(rows)):
            for i, row in enumerate(rows):
                try:
                    puzzle, answer = decode(row)
                except ValueError:
                    with self.assertRaises(ValueError):
                        self.train.read(np.array([i], dtype="u4"))
                else:
                    batch = self.train.read(np.array([i], dtype="u4"))
                    assert_array_equal(batch.puzzles[0], puzzle.ravel())
                    assert_array_equal(batch.solutions[0], answer.ravel())

    def test_direct_fill_threads_and_symmetries(self):
        ids = np.arange(12, dtype="u4")
        raw = self.train.read(ids)
        view = self.train.read(ids, 99)
        self.assertFalse(np.array_equal(raw.puzzles, view.puzzles))
        assert_array_equal(solution_keys(raw.solutions), solution_keys(view.solutions))
        assert_array_equal((raw.puzzles == 0).sum(1), (view.puzzles == 0).sum(1))
        self.assertTrue(np.all((view.puzzles == 0) | (view.puzzles == view.solutions)))
        # Exercise the partial buffer stride with more than one decode task.
        rows = np.resize(ids, 2049)
        buf = np.full((2, 2050, 81), 255, "u1")
        with ThreadPoolExecutor(2) as pool:
            got = self.train.read(rows, 99, out=buf[:, :-1], pool=pool)
            with patch.object(pool, "submit", wraps=pool.submit) as submit:
                small = self.train.read(rows[:512], 99, pool=pool)
                self.assertGreaterEqual(submit.call_count, 2)
                assert_array_equal(small.puzzles, got.puzzles[:512])
                submit.reset_mock()  # Release closures that own the Windows memory maps.
        self.assertTrue(np.shares_memory(got.puzzles, buf))
        assert_array_equal(got.puzzles, view.puzzles[rows])
        assert_array_equal(got.solutions, view.solutions[rows])
        assert_array_equal(buf[:, -1], 255)

    def test_sequential_pass_without_index(self):
        train = PackedSplit(self.root, "train")
        for seed in (4, 5):
            sampler = OfflineSampler(train, seed=seed)
            batches = list(sampler.batches(12, 5))
            assert_array_equal(np.concatenate([ids for ids, _ in batches]), np.arange(12))
            self.assertEqual([len(ids) for ids, _ in batches], [5, 5, 2])
            raw = list(sampler.load(5, start=1, workers=2, augment=False))
            want = train.read(np.arange(1, 12))
            assert_array_equal(np.concatenate([b.puzzles for b in raw]), want.puzzles)
            assert_array_equal(np.concatenate([b.solutions for b in raw]), want.solutions)
            for i, row in enumerate(BOARDS[1:12]):
                p, s = decode(row)
                assert_array_equal(want.puzzles[i], p.ravel())
                assert_array_equal(want.solutions[i], s.ravel())

    def test_partial_download_and_integrity(self):
        # No files from inactive groups are required.
        (self.root / "train/group_1/00000/boards.npy").unlink()
        (self.root / "train/group_2/00001/boards.npy").write_bytes(b"bad")
        sampler = OfflineSampler(self.train, seed=4, weights=[0, 0, 0, 1])
        ids = np.concatenate([i for i, _ in sampler.batches(3, 2)])
        assert_array_equal(ids, [3, 7, 11])
        got = list(sampler.load(2, augment=False))
        actual = np.concatenate([batch.solutions for batch in got])
        assert_array_equal(actual, [decode(BOARDS[i])[1].ravel() for i in ids])
        with self.assertRaises(FileNotFoundError):
            OfflineSampler(self.train, seed=4, weights=[0, 1, 0, 0])
        partial = OfflineSampler(self.train, seed=4, weights=[0, 0, 1, 0])
        self.assertEqual(len(next(partial.load(2, count=2))), 2)
        with self.assertRaisesRegex(ValueError, "Checksum"):
            list(partial.load(2))

    def test_arbitrary_logical_ids_span_shards(self):
        ids = np.array([10, 0, 3, 9, 7, 7, 8, 1], "u4")
        got = self.train.read(ids, 1234)
        with patch.object(self.train, "boards", BOARDS[:12]):
            flat = self.train.read(ids, 1234)
        assert_array_equal(got.puzzles, flat.puzzles)
        assert_array_equal(got.solutions, flat.solutions)

    def test_shard_growth_preserves_rows_and_views(self):
        earlier = self.root/"earlier"
        earlier.mkdir()
        fixture(earlier, train_count=8)
        before = PackedSplit(earlier, "train")
        for g in range(4):
            path = f"train/group_{g}/00000/boards.npy"
            self.assertEqual((earlier/path).read_bytes(), (self.root/path).read_bytes())
            assert_array_equal(training_rows(g, 1, 2, root=self.root), BOARDS[[4+g, 8+g]])
        for args in ((4, 0, 1), (0, -1, 1), (0, 1, 3), (0, 3, 0)):
            with self.assertRaises(ValueError):
                training_rows(*args, root=self.root)
        ids = np.arange(8, dtype="u4")
        old = before.read(ids, 99)
        new = self.train.read(ids, 99)
        assert_array_equal(old.puzzles, new.puzzles)
        assert_array_equal(old.solutions, new.solutions)

    def test_recycle_only_after_last_view(self):
        free = deque(maxlen=2)
        storage = _batch_buffer(free, 32)
        storage.fill(7)
        address = storage.ctypes.data
        puzzle = storage[0, 0, ::2]
        solution = memoryview(storage[1, -1])
        del storage
        self.assertFalse(free)
        del puzzle
        self.assertFalse(free)
        self.assertEqual(solution.tobytes(), bytes([7]) * 81)
        solution.release()
        self.assertEqual(len(free), 1)
        reused = _batch_buffer(free, 32)
        self.assertEqual(reused.ctypes.data, address)
        self.assertFalse(free)

        # Holding one array after iteration ends must not keep the pool alive.
        ref = weakref.ref(free)
        del free
        self.assertIsNone(ref())
        assert_array_equal(reused, 7)

    def test_retained_slices_across_prefetch_chunks(self):
        sampler = OfflineSampler(self.train, seed=5)
        # Each job groups 256 small batches. Cross the whole prefetch queue
        # several times, then end with a partial batch and a partial chunk.
        count = 3 * 256 * 10 + 2
        batches = sampler.load(3, workers=1, count=count)
        puzzles = next(batches).puzzles[::2]
        solutions = next(batches).solutions[:, ::3]
        expected_p, expected_s = puzzles.copy(), solutions.copy()
        seen = 6
        for batch in batches:
            seen += len(batch)
        self.assertEqual(seen, count)
        self.assertEqual(len(batch), 2)
        assert_array_equal(puzzles, expected_p)
        assert_array_equal(solutions, expected_s)

    def test_prefetch_views_and_tail(self):
        for weights in ([1]*4, [3, 2, 1, 0]):
            sampler = OfflineSampler(self.train, seed=71, weights=weights)
            jobs = list(sampler.batches(31, 5, start=2))
            for workers in (1, 3):
                batches = list(sampler.load(5, start=2, count=31, workers=workers))
                for (ids, view), batch in zip(jobs, batches, strict=True):
                    expected = self.train.read(ids, view)
                    assert_array_equal(batch.puzzles, expected.puzzles)
                    assert_array_equal(batch.solutions, expected.solutions)
        for args in (dict(batch_size=0), dict(batch_size=5, workers=0)):
            with self.assertRaises(ValueError):
                list(sampler.load(**args))

    def test_epoch_mix_and_resume(self):
        for weights, quotas in [([1]*4, (3, 3, 3, 3)), ([1, 2, 3, 0], (1, 2, 3, 0)),
                                ([0, 0, 0, 1], (0, 0, 0, 3))]:
            sampler = OfflineSampler(self.train, seed=42, weights=weights)
            self.assertEqual(sampler.quotas, quotas)
            n = sampler.epoch_size
            batches = list(sampler.batches(2*n, 5))
            self.assertEqual(len(batches), 2*((n+4)//5))
            order = np.concatenate([ids for ids, _ in batches])
            views = np.concatenate([np.full(len(ids), k, np.uint64) for ids, k in batches])
            self.assertNotEqual(views[0], views[n])
            assert_array_equal(order[:n], order[n:])
            for g, quota in enumerate(quotas):
                ids = order[:n]
                assert_array_equal(ids[ids % 4 == g], 4 * np.arange(quota) + g)
            for epoch in np.split(order, 2):
                self.assertEqual(len(np.unique(epoch)), n)
                assert_array_equal(np.bincount(epoch % 4, minlength=4), quotas)
            for start in [0, 1, n-1, n, n+1]:
                tail = list(sampler.batches(2*n-start, 5, start=start))
                assert_array_equal(np.concatenate([ids for ids, _ in tail]), order[start:])
                assert_array_equal(np.concatenate([np.full(len(ids), k, np.uint64)
                                                   for ids, k in tail]), views[start:])
        for w in ([0]*4, [1, 1, 1, -1], [1, 2, 3], [1, 1, 1, float("nan")]):
            with self.assertRaises(ValueError):
                OfflineSampler(self.train, seed=0, weights=w)

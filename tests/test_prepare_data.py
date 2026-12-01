
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from src.prepare_data import (
    find_split_files,
    sample_files,
    save_manifest,
    inspect_h5,
)


class TestPrepareData(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.train_dir = (
            self.root / "data" / "Berlin_2018" / "Berlin"
            / "Berlin_training"
        )
        self.train_dir.mkdir(parents=True)

        # Create small dummy HDF5 files for testing.
        for name in ["20181219_100m_bins.h5",
                     "20181221_100m_bins.h5",
                     "20181224_100m_bins.h5"]:
            with h5py.File(self.train_dir / name, "w") as f:
                f.create_dataset(
                    "traffic",
                    data=np.zeros((4, 8, 8, 2), dtype=np.float32),
                )

    def tearDown(self):
        self.temp.cleanup()

    def test_find_training_files(self):
        files = find_split_files(
            self.root / "data", "Berlin", "training"
        )
        self.assertEqual(len(files), 3)

    def test_sampling_is_reproducible(self):
        files = find_split_files(
            self.root / "data", "Berlin", "training"
        )
        first = sample_files(files, 2, seed=42)
        second = sample_files(files, 2, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)

    def test_sampling_never_exceeds_available_files(self):
        files = find_split_files(
            self.root / "data", "Berlin", "training"
        )
        self.assertEqual(len(sample_files(files, 10)), 3)

    def test_manifest_is_saved(self):
        files = find_split_files(
            self.root / "data", "Berlin", "training"
        )
        output = self.root / "sampled_data" / "train.csv"

        manifest = save_manifest(
            files[:2], output, self.root, "Berlin", "train"
        )

        self.assertTrue(output.exists())
        self.assertEqual(len(manifest), 2)
        self.assertIn("relative_path", manifest.columns)

    def test_h5_structure_is_inspected(self):
        file_path = self.train_dir / "20181219_100m_bins.h5"
        info = inspect_h5(file_path)

        self.assertIn("traffic", info)
        self.assertEqual(info["traffic"]["shape"], (4, 8, 8, 2))


if __name__ == "__main__":
    unittest.main()

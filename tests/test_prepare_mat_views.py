import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.io as sio

from datasets.prepare_mat_views import load_views


class PrepareMatViewsTest(unittest.TestCase):
    def test_noisymnist_split_layout_is_concatenated_in_split_order(self):
        rng = np.random.default_rng(0)
        sizes = {"": 6, "V": 2, "Te": 3}
        data = {}
        for split, size in sizes.items():
            data[f"X{split}1"] = rng.random((size, 4))
            data[f"X{split}2"] = rng.random((size, 4))
        data["trainLabel"] = np.arange(1, 7).reshape(-1, 1) % 3 + 1
        data["tuneLabel"] = np.array([[1], [2]])
        data["testLabel"] = np.array([[3], [1], [2]])
        data["NUMVALID"] = np.array([[1]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "noisy.mat"
            sio.savemat(path, data)
            views, labels = load_views(path)
        self.assertEqual(len(views), 2)
        self.assertEqual([view.shape for view in views], [(11, 4), (11, 4)])
        np.testing.assert_allclose(views[0][:6], data["X1"])
        np.testing.assert_allclose(views[1][6:8], data["XV2"])
        np.testing.assert_allclose(views[0][8:], data["XTe1"])
        self.assertEqual(labels.min(), 0)
        self.assertEqual(labels.tolist()[-3:], [2, 0, 1])

    def test_x_view_keys_with_y_labels(self):
        rng = np.random.default_rng(1)
        data = {"X1": rng.random((5, 3)), "X2": rng.random((5, 2)), "Y": np.arange(5).reshape(1, -1) % 2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two.mat"
            sio.savemat(path, data)
            views, labels = load_views(path)
        self.assertEqual([view.shape for view in views], [(5, 3), (5, 2)])
        self.assertEqual(labels.tolist(), [0, 1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()

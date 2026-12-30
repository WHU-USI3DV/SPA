"""CPU regression checks for the SPA depth conventions."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from runtime import evaluate


class EvaluationTest(unittest.TestCase):
    def batch(self, distances):
        target = torch.tensor(distances, dtype=torch.float32).reshape(1, 1, 1, -1)
        return dict(scene_id=["frame"], K_crop=torch.eye(3)[None],
                    result=SimpleNamespace(target=target, prediction=target + 1,
                                           valid_mask=torch.ones_like(target, dtype=torch.bool)))

    @patch("runtime.forward", side_effect=lambda net, batch, device: batch["result"])
    def test_radial_mask_and_camera_z(self, _forward):
        # Pixel 1 remains valid despite its z falling below the radial cutoff.
        batches = [self.batch([4.5, 0.5, 5.0]), self.batch([0.1])]
        net = torch.nn.Identity()
        z = evaluate(net, batches, "cpu", depth_axis="z")
        self.assertEqual((z["frames"], z["empty_frames"], z["valid_pixels"]), (2, 1, 2))
        self.assertAlmostEqual(z["rmse_m"], 0.75 ** 0.5, places=6)
        radial = evaluate(net, batches, "cpu")
        self.assertAlmostEqual(radial["rmse_m"], 1.0)
        with self.assertRaisesRegex(RuntimeError, "No valid"):
            evaluate(net, batches[1:], "cpu", depth_axis="z")


if __name__ == "__main__":
    unittest.main()

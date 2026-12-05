"""Geometry checks for the anchored library-coordinate transformation.

Run with `tools/phenix-2.3-6249/bin/phenix.python -m unittest discover -s tests -p 'test_rebuilding_frames.py'`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "archive"))
try:
    from rebuild_coupled_pair import rotate
    from rebuild_sidechains import anchor_basis

    HAS_PHENIX = True
except ImportError:
    HAS_PHENIX = False


@unittest.skipUnless(HAS_PHENIX, "Phenix iotbx environment required for sidechain frame geometry tests.")
class AnchoredGeometryTests(unittest.TestCase):
    """Verify rigid-body anchor basis and torsion-rotation geometry helpers."""

    def setUp(self) -> None:
        """Initialize ideal backbone anchor coordinates."""
        self.ideal = {
            "CB": np.array([0.0, 0.0, 0.0]),
            "CA": np.array([1.0, 0.0, 0.0]),
            "N": np.array([1.0, 1.0, 0.0]),
        }

    def test_known_rigid_transform(self) -> None:
        """Verify anchor basis recovers an exact rigid rotation and translation."""
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        translation = np.array([3.0, 4.0, -2.0])
        actual = {k: v @ rotation.T + translation for k, v in self.ideal.items()}
        point = np.array([-0.3, 0.8, 0.4])
        mapped = (point - self.ideal["CB"]) @ anchor_basis(self.ideal) @ anchor_basis(actual).T + actual["CB"]
        np.testing.assert_allclose(mapped, point @ rotation.T + translation, atol=1e-12)

    def test_preserves_sidechain_distances_and_junction_angle(self) -> None:
        """Verify internal sidechain distances, junction angle, and right-handed orientation."""
        actual = {
            "CB": np.array([4.0, 2.0, 3.0]),
            "CA": np.array([4.0, 3.6, 3.0]),
            "N": np.array([3.0, 3.2, 3.1]),
        }
        points = np.array([[-0.5, 0.8, 0.3], [-1.2, 1.1, 0.6], [-1.3, 0.2, 0.2]])
        transformed = points @ anchor_basis(self.ideal) @ anchor_basis(actual).T + actual["CB"]
        for i in range(len(points)):
            for j in range(i):
                self.assertAlmostEqual(
                    np.linalg.norm(points[i] - points[j]),
                    np.linalg.norm(transformed[i] - transformed[j]),
                    places=12,
                )
        before = np.dot(points[0] / np.linalg.norm(points[0]), self.ideal["CA"])
        axis = (actual["CA"] - actual["CB"]) / np.linalg.norm(actual["CA"] - actual["CB"])
        after = np.dot((transformed[0] - actual["CB"]) / np.linalg.norm(transformed[0] - actual["CB"]), axis)
        self.assertAlmostEqual(before, after, places=12)
        self.assertGreater(np.linalg.det(anchor_basis(self.ideal) @ anchor_basis(actual).T), 0.99999)

    def test_rejects_collinear_anchors(self) -> None:
        """Verify collinear backbone anchors raise ValueError."""
        invalid = {**self.ideal, "N": np.array([2.0, 0.0, 0.0])}
        with np.errstate(invalid="ignore", divide="ignore"):
            with self.assertRaises(ValueError):
                anchor_basis(invalid)

    def test_torsion_rotation_preserves_axis_and_unselected_atoms(self) -> None:
        """Verify torsion rotation moves only selected atoms around the bond axis."""
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [3.0, 4.0, 5.0]])
        rotated = rotate(points, points[0], points[1], [2], 90.0)
        np.testing.assert_allclose(rotated[2], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_array_equal(rotated[[0, 1, 3]], points[[0, 1, 3]])
        self.assertAlmostEqual(
            np.linalg.norm(rotated[2] - rotated[1]),
            np.linalg.norm(points[2] - points[1]),
            places=12,
        )


if __name__ == "__main__":
    unittest.main()

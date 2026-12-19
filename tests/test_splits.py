"""Tests verifying 1 km site-linkage splits never leak sites across folds."""
import unittest
import numpy as np
import pandas as pd

from gpbayes.splits import site_groups


class TestSplits(unittest.TestCase):
    def test_same_coordinates_different_names_merge_into_one_site(self):
        df = pd.DataFrame({
            "gid": ["A", "B", "C", "D"],
            "lat": [44.000, 44.000, 44.004, 52.000],   # A, B identical; C ~0.44 km away; D far away
            "lon": [20.000, 20.000, 20.000, 0.000],
            "locality": ["Area_East", "Area_West", "Area_North", "London"],
        })
        sg = site_groups(df, link_km=1.0)
        self.assertEqual(sg[0], sg[1])
        self.assertEqual(sg[0], sg[2])
        self.assertNotEqual(sg[0], sg[3])

    def test_same_locality_name_merges_even_if_coords_jittered(self):
        df = pd.DataFrame({
            "gid": ["A", "B", "C"],
            "lat": [44.0, 44.05, 50.0],
            "lon": [20.0, 20.05, 10.0],
            "locality": ["SameSite", "SameSite", "OtherSite"],
        })
        sg = site_groups(df, link_km=1.0)
        self.assertEqual(sg[0], sg[1])
        self.assertNotEqual(sg[0], sg[2])

    def test_real_folds_have_zero_site_overlap(self):
        from gpbayes.paths import FOLDS_PATH
        if not FOLDS_PATH.exists():
            self.skipTest("data/splits/folds.csv not present")
        f = pd.read_csv(FOLDS_PATH)
        # Every site ID must map to exactly one site_fold
        folds_per_site = f.groupby("site")["site_fold"].nunique()
        self.assertEqual(int(folds_per_site.max()), 1)
        # Every publication must map to exactly one study_fold
        folds_per_pub = f.groupby("pub")["study_fold"].nunique()
        self.assertEqual(int(folds_per_pub.max()), 1)


if __name__ == "__main__":
    unittest.main()

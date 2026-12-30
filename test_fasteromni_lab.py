import unittest
from fractions import Fraction as F

import fasteromni_lab as L


class TestFasterOmni(unittest.TestCase):
    def test_tokens_per_frame(self):
        self.assertEqual(L.tokens_per_frame(), 360)

    def test_amdahl_ceiling(self):
        self.assertEqual(L.amdahl_ceiling(L.HOST_SHARE), F(1000, 401))
        self.assertLess(L.CORE, L.amdahl_ceiling(L.HOST_SHARE))
        self.assertGreater(L.FULL, L.amdahl_ceiling(L.HOST_SHARE))

    def test_followup_fraction(self):
        self.assertEqual(L.followup_fraction(), F(556, 1322))

    def test_harmonic_mix_below_headline(self):
        w = L.followup_fraction()
        mix = L.harmonic_mix([(L.CORE, 1 - w), (L.FOLLOW, w)])
        self.assertAlmostEqual(float(mix), 2.1941, places=4)
        self.assertLess(mix, L.FULL)

    def test_follow_weight_needed(self):
        need = L.follow_weight_needed(L.FULL, L.CORE, L.FOLLOW)
        self.assertAlmostEqual(float(need) * 100, 74.22, places=2)

    def test_implied_first_speedup(self):
        w = L.followup_fraction()
        first = L.implied_first_speedup(L.FULL, L.FOLLOW, w)
        self.assertAlmostEqual(float(first), 2.5566, places=4)
        # kiểm tra ngược: hỗn hợp của first + follow-up = Full
        self.assertEqual(L.harmonic_mix([(first, 1 - w), (L.FOLLOW, w)]), L.FULL)

    def test_vram(self):
        self.assertAlmostEqual(float(L.vram_cut_fraction() * 100), 18.2030, places=4)
        self.assertGreater(L.VRAM_AFTER, 24)
        self.assertAlmostEqual(float(L.gib_to_gb(L.VRAM_AFTER)), 26.39, places=2)

    def test_accuracy_counts(self):
        self.assertEqual(L.implied_correct(L.ACC)[0], 1016)
        self.assertEqual(L.implied_correct(L.ACC_BASE)[0], 1034)
        self.assertEqual(L.accuracy_gap_pp(), F(136, 100))

    def test_audio_subset(self):
        self.assertAlmostEqual(float(F(L.AUDIO_Q, L.QUESTIONS) * 100), 90.02, places=2)
        self.assertAlmostEqual(float(L.AUDIO_FULL / L.OMNIZIP), 3.3426, places=4)

    def test_selector_slower(self):
        self.assertAlmostEqual(float(1 / L.SELECTOR), 1.6129, places=4)

    def test_minicpm_implied_first(self):
        w = L.followup_fraction()
        first = L.implied_first_speedup(L.MINI, L.MINI_FOLLOW, w)
        self.assertAlmostEqual(float(first), 1.8085, places=4)


if __name__ == "__main__":
    unittest.main()

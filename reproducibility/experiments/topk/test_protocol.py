import unittest
import numpy as np

from run_experiment import (calibration_scores, candidate_mask,
                            conformal_quantile, features, top_indices)


class ProtocolTests(unittest.TestCase):
    def test_unobserved_future_cannot_change_past_features(self):
        rng = np.random.default_rng(3)
        prices = np.exp(np.cumsum(rng.normal(0, .01, (80, 30)), axis=0))
        valid = np.ones_like(prices, dtype=bool)
        a, ea, sa = features(prices, valid)
        changed = prices.copy()
        changed[51:] *= rng.uniform(.1, 10, (29, 30))
        b, eb, sb = features(changed, valid)
        np.testing.assert_allclose(a[20:51], b[20:51])
        np.testing.assert_array_equal(ea[:51], eb[:51])
        np.testing.assert_allclose(sa[20:51], sb[20:51])

    def test_constant_asset_normalization_does_not_leak_future_scale(self):
        rng = np.random.default_rng(4)
        prices = np.exp(np.cumsum(rng.normal(0, .01, (70, 20)), axis=0))
        valid = np.ones_like(prices, dtype=bool)
        a, _, sa = features(prices, valid)
        b, _, sb = features(prices*rng.uniform(.01, 100, 20), valid)
        np.testing.assert_allclose(a[20:], b[20:], atol=1e-12)
        np.testing.assert_allclose(sa[20:], sb[20:], atol=1e-12)

    def test_nonconformity_event_equals_complete_topk_containment(self):
        rng = np.random.default_rng(5)
        for _ in range(100):
            pred, truth = rng.normal(size=(2, 50))
            rank, gap, scaled = calibration_scores(pred, truth, 5, .7)
            actual = top_indices(truth, 5)
            for mode, q, scale in [('rank', rank, 1), ('gap', gap, 1), ('gap', scaled, .7)]:
                mask = candidate_mask(pred, 5, q+1e-10, mode, scale)
                self.assertTrue(mask[actual].all())

    def test_finite_sample_quantile_and_insufficient_calibration(self):
        self.assertEqual(conformal_quantile([1, 2, 3, 4], .4), 3)
        self.assertTrue(np.isinf(conformal_quantile([1, 2, 3, 4], .05)))
        self.assertTrue(np.isinf(conformal_quantile([], .1)))

    def test_ties_produce_safe_expansion_not_arbitrary_exclusion(self):
        pred = np.zeros(30)
        mask = candidate_mask(pred, 5, 0, 'gap')
        self.assertEqual(mask.sum(), 30)


if __name__ == '__main__':
    unittest.main()

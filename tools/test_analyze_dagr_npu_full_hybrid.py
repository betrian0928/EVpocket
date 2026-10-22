import unittest

from analyze_dagr_npu_full_hybrid import bootstrap, group_stats


class FullHybridBootstrapTests(unittest.TestCase):
    def test_constant_paired_difference_and_fixed_seed(self):
        constant = bootstrap([-2000000] * 10, repetitions=100, seed=20260908)
        for key in ("mean_delta_95ci", "median_delta_95ci"):
            self.assertEqual(constant[key], dict(low_ms=-2.0, high_ms=-2.0, includes_zero=False))
        values = [-1000000, 2000000, 3000000, 4000000]
        self.assertEqual(bootstrap(values, 100, 20260908), bootstrap(values, 100, 20260908))

    def test_savings_and_delta_are_formed_within_pairs(self):
        rows = [dict(index=i, vulkan=dict(vulkanWallNs=v, thermalBefore=1, thermalAfter=1),
                     hybrid=dict(hybridWallNs=h, thermalBefore=1, thermalAfter=1))
                for i, (v, h) in enumerate(((10000000, 9000000), (20000000, 23000000)))]
        result = group_stats(rows, repetitions=100, seed=20260908)
        self.assertEqual(result["paired_delta"]["raw_values"], [-1000000, 3000000])
        self.assertEqual(result["paired_time_saved_percent"]["raw_values"], [10.0, -15.0])
        self.assertEqual(result["paired_time_saved_percent"]["median"], -2.5)
        self.assertEqual(result["hybrid_faster_pairs"], 1)
        self.assertTrue(result["bootstrap"]["mean_delta_95ci"]["includes_zero"])


if __name__ == "__main__":
    unittest.main()

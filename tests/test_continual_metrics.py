import unittest

from core.continual_metrics import continual_metrics


class ContinualMetricTests(unittest.TestCase):
    def test_signed_bwt_and_identity(self):
        diagonal = {0: 0.7, 1: 0.4, 2: 0.8}
        for final, expected in (({0: 0.4, 1: 0.5, 2: 0.8}, -0.1), ({0: 0.9, 1: 0.6, 2: 0.8}, 0.2)):
            metrics = continual_metrics(final, diagonal, [0, 1, 2])
            self.assertAlmostEqual(metrics["bwt"], expected)
            self.assertAlmostEqual(metrics["learning_accuracy"], 1.9/3)
            self.assertAlmostEqual(sum(final.values())/3, (2*metrics["historical_accuracy"]+final[2])/3)

    def test_one_stage_and_missing_diagonal(self):
        self.assertEqual(continual_metrics({0: 0.4}, {0: 0.4}, [0]),
                         {"historical_accuracy": None, "learning_accuracy": 0.4, "bwt": None})
        self.assertIsNone(continual_metrics({0: 0.0, 1: 0.7}, {1: 0.7}, [0, 1])["bwt"])

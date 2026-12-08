import math
import unittest

from holdout import build_split, recommend_unseen, single_item_metrics


def sample_rows():
    rows = [("heavy", f"b{i}", 1) for i in range(8)]
    rows += [("heavy", "unread", 0)]
    rows += [("light", f"b{i}", 1) for i in range(3)]
    return rows


class BuildSplitTest(unittest.TestCase):
    def test_light_reader_is_not_evaluated(self):
        _, validation, test = build_split(sample_rows())
        self.assertNotIn("light", validation)
        self.assertNotIn("light", test)

    def test_holdouts_are_distinct_reads_missing_from_training(self):
        train, validation, test = build_split(sample_rows())
        self.assertNotEqual(validation["heavy"], test["heavy"])
        train_books = {book for user, book, _ in train if user == "heavy"}
        self.assertNotIn(validation["heavy"], train_books)
        self.assertNotIn(test["heavy"], train_books)
        self.assertEqual(len(train_books), 7)

    def test_split_is_reproducible(self):
        self.assertEqual(build_split(sample_rows()), build_split(sample_rows()))


class MetricsTest(unittest.TestCase):
    def test_first_position_scores_one(self):
        self.assertEqual(single_item_metrics(["a", "b"], "a"), {"hit": 1.0, "ndcg": 1.0, "ap": 1.0})

    def test_third_position(self):
        result = single_item_metrics(["a", "b", "c"], "c")
        self.assertAlmostEqual(result["ndcg"], 1 / math.log2(4))
        self.assertAlmostEqual(result["ap"], 1 / 3)

    def test_miss_outside_cutoff(self):
        self.assertEqual(single_item_metrics(["a", "b", "c"], "c", k=2)["hit"], 0.0)

    def test_seen_books_are_removed_before_ranking(self):
        scores = {"seen": 0.9, "x": 0.5, "y": 0.4}
        self.assertEqual(recommend_unseen(scores, {"seen"}, k=2), ["x", "y"])


if __name__ == "__main__":
    unittest.main()

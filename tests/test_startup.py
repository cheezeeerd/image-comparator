import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from image_comparator.app import app
from image_comparator.app.rules import QueryQueryRules


class TestStartup(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.pairs = folder / "verification_data.csv"
        self.saved = folder / "answers.csv"
        self.enterContext(patch.object(app, "DATA_CSV", self.pairs))
        self.enterContext(patch.object(app, "ANS_CSV", self.saved))
        self.message = self.enterContext(patch.object(app, "messagebox"))
        for method in ("_build_ui", "_bind_keys", "load_row"):
            self.enterContext(patch.object(app.App, method))
        self.data = pd.DataFrame({"image_id1": [10], "image_id2": [20], "identity1": ["A"], "identity2": ["B"]})
        self.data.to_csv(self.pairs, index=False)
        self.dataset = Mock()
        self.dataset.rules_cls = QueryQueryRules
        self.dataset.get_index_query.return_value = 0
        self.dataset.get_index_database.return_value = 1

    def test_unusable_save_is_left_in_place(self):
        good = self.data.assign(answer="different", time=1.25)
        examples = {"wrong pairs": good.iloc[:0], "no time": good.drop(columns="time"), "partial answer": good.assign(answer="differen"), "partial time": good.assign(time=None)}
        for name, bad in examples.items():
            with self.subTest(name=name):
                self.message.reset_mock()
                bad.to_csv(self.saved, index=False)
                contents = self.saved.read_bytes()
                review = app.App(Mock(), self.dataset, "test")
                self.assertTrue(review.closed)
                review.load_row.assert_not_called()
                self.message.showerror.assert_called_once()
                self.assertEqual(self.saved.read_bytes(), contents)

    def test_missing_image_closes_review(self):
        self.dataset.get_index_database.return_value = None
        review = app.App(Mock(), self.dataset, "test")
        self.assertTrue(review.closed)
        review.load_row.assert_not_called()
        self.assertFalse(self.saved.exists())

    def test_conflict_points_to_pair(self):
        data = pd.concat([self.data] * 3, ignore_index=True).assign(identity1=["A", "B", "A"], identity2=["B", "C", "C"])
        data.to_csv(self.pairs, index=False)
        data.assign(answer=["same", "same", "different"], time=1.0).to_csv(self.saved, index=False)
        review = app.App(Mock(), self.dataset, "test")
        self.assertTrue(review.closed)
        self.assertIn("Pair 3", self.message.showerror.call_args.args[1])

    def test_resume(self):
        self.data.assign(answer="different", time=1.25).to_csv(self.saved, index=False)
        review = app.App(Mock(), self.dataset, "test")
        self.assertFalse(review.closed)
        self.assertEqual(review.answers.at[0, "answer"], "different")
        self.assertEqual(review.answers.at[0, "time"], 1.25)
        review.load_row.assert_called_once()

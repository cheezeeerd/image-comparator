import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from image_comparator.app import app
from image_comparator.app.rules import ANS_NEG, ANS_POS, QueryQueryRules


class TestSaving(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "answers.csv"
        self.enterContext(patch.object(app, "ANS_CSV", self.path))
        self.error = self.enterContext(patch.object(app.messagebox, "showerror"))
        self.review = review = app.App.__new__(app.App)
        review.dataset = Mock()
        review.rules_cls = QueryQueryRules
        review.idx = 1
        review.answers = pd.DataFrame({"identity1": ["A", "B"], "identity2": ["B", "C"], "answer": [ANS_NEG, None], "time": [2.0, 0.0]}, dtype=object)
        review.answers.to_csv(self.path, index=False)
        self.saved = self.path.read_bytes()
        review.answers["index1"] = [0, 1]
        review.answers["index2"] = [1, 2]
        review._initialize_skipping()
        review._elapsed_since_plot = Mock(return_value=1.25)
        review.next = Mock()

    def test_interrupted_save_and_retry(self):
        def fail(path, **kwargs):
            Path(path).write_text("identity1,")
            raise OSError("Disk full")

        with patch.object(pd.DataFrame, "to_csv", side_effect=fail):
            self.review.on_same()
        self.error.assert_called_once()
        self.assertEqual(self.path.read_bytes(), self.saved)
        self.review.next.assert_not_called()
        self.assertFalse(self.review.rules.answer_exists(1))

        self.review.on_same()
        self.review.next.assert_called_once()
        saved = app.read_answers(self.path)
        self.assertEqual(saved["answer"].tolist(), [ANS_NEG, ANS_POS])
        self.assertEqual(saved["time"].tolist(), [2.0, 1.25])
        self.assertEqual(saved.columns.tolist(), ["identity1", "identity2", "answer", "time"])

    def test_locked_file_on_next(self):
        with patch.object(app.os, "replace", side_effect=PermissionError("File in use")):
            self.review.on_next()
        self.error.assert_called_once()
        self.review.next.assert_not_called()
        self.assertEqual(self.review.answers.at[1, "time"], 0)
        self.assertEqual(self.path.read_bytes(), self.saved)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

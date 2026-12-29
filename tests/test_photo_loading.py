import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from image_comparator.app import app
from image_comparator.app.rules import ANS_NEG, ImageImageRules


class TestPhotoLoading(unittest.TestCase):
    def test_missing_photo_on_second_pair(self):
        pairs = pd.DataFrame({"image_id1": [0, 1], "image_id2": [2, 3], "similarity_orig": 10})
        for side in ("1", "2"):
            pairs["encounter" + side] = pairs["image_id" + side]
            pairs["identity" + side] = "unknown"
        photos = Mock(metadata=pd.DataFrame({"path": list("abcd")}))
        dataset = Mock(rules_cls=ImageImageRules, next_column=None, query=photos, database=photos, get_index_query=int, get_index_database=int)

        for retry in (False, True):
            with self.subTest(retry=retry), tempfile.TemporaryDirectory() as folder:
                data = Path(folder) / "verification_data.csv"
                answers = Path(folder) / "answers.csv"
                pairs.to_csv(data, index=False)
                with (
                    patch.multiple(app, DATA_CSV=data, ANS_CSV=answers, tk=Mock(), ttk=Mock()),
                    patch.object(app.App, "load_images", side_effect=[("a", "c"), ValueError("Cannot load d"), ("b", "d")]),
                    patch.object(app.App, "_show_image") as show,
                    patch.object(app.messagebox, "askretrycancel", return_value=retry) as prompt,
                ):
                    review = app.App(Mock(), dataset, "test")
                    review.on_diff()
                    self.assertIn("pair 2", prompt.call_args.args[1])
                    self.assertEqual(review.closed, not retry)
                    if retry:
                        self.assertEqual(review.idx_shown, 1)
                        show.assert_called_with("d", "r")
                    else:
                        review.root.destroy.assert_called_once()
                    saved = pd.read_csv(answers)
                    self.assertEqual(saved.at[0, "answer"], ANS_NEG)
                    self.assertTrue(pd.isna(saved.at[1, "answer"]))

import unittest
from io import StringIO
from unittest.mock import MagicMock, Mock, call

import pandas as pd

from image_comparator.app.app import App
from image_comparator.app.rules import QueryDatabaseRules
from image_comparator.app.utils import read_answers


class TestToggle(unittest.TestCase):
    def test_database_heads_with_numeric_identities(self):
        answers = read_answers(StringIO("identity1,identity2,encounter1,encounter2,answer\nunknown,31,1,2,\n"))
        database = MagicMock()
        database.metadata = pd.DataFrame(
            {
                "identity": [31, 52, 31, 31],
                "label": ["head", "head", "head", "flipper"],
                "score": [0.6, 0.9, 0.8, 1.0],
            }
        )
        database.__getitem__.side_effect = lambda i: f"photo {i}"
        app = App.__new__(App)
        app.dataset = Mock(database=database)
        app.rules = QueryDatabaseRules(answers, Mock(), database)
        app.answers = answers
        app.idx = 0

        # Start at the best head unless the original match already shows it.
        for original, order in [(3, [2, 0, 2]), (2, [0, 2, 0])]:
            with self.subTest(original=original):
                app.answers["index2"] = original
                app._reset_i_lr()
                app._show_image = Mock()
                for _ in order:
                    app.on_toggle_right()

                self.assertEqual(app._show_image.call_args_list, [call(f"photo {i}", "r") for i in order])

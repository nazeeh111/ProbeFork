"""Direct small-table reference for the native score support and path attribution."""

from __future__ import annotations

import os
import shutil
import unittest
from itertools import combinations_with_replacement
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None

from .verify import Independent, groups


@unittest.skipUnless(np is not None and hasattr(np, "bitwise_count"), "needs NumPy 2")
@unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "needs a C++17 compiler")
class Archives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from . import paths

        cls.engine = paths
        cls.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.executable = paths.compile_solver(cls.temp.name)

    def test_all_four_row_menus(self):
        menus = list(combinations_with_replacement(range(8), 3))
        tables = [Independent(4, menu) for menu in menus]
        for h in range(4):
            values = self.engine.spectrum(self.executable, np.array(menus), 4, h)
            for table, (v, fixed, cell, depth, win, miss, reach) in zip(
                tables, zip(*values, strict=True), strict=True
            ):
                ref = table.report(h)
                self.assertEqual(v, ref["optimum"])
                expected = [next(c for c in table.classes if c >> i & 1) for i in range(4)]
                self.assertEqual(cell.tolist(), expected)
                for key, got in (
                    ("minimum_tests", depth),
                    ("solve_loss", win),
                    ("miss_loss", miss),
                ):
                    costs = [(-1 if r[key] is None else r[key]) for r in ref["rows"]]
                    self.assertEqual(got.tolist(), costs)
                optimum = 0
                attainable = [0] * 8
                for subset in range(8):
                    if subset.bit_count() <= h:
                        sets = groups(table.words, subset).values()
                        done = sum(c for c in sets if c in table.classes)
                        optimum = max(optimum, done.bit_count())
                        for prefix in range(8):
                            if subset & prefix == prefix:
                                attainable[prefix] |= done
                self.assertEqual(fixed, optimum)
                self.assertEqual(reach.tolist(), attainable)

    def test_path_mutations(self):
        cols = np.array([[10, 12]], dtype=np.uint32)
        _, _, cells, _, _, _, reach = self.engine.spectrum(self.executable, cols, 4, 2)

        def replay(trace):
            return self.engine.decisions(trace, cols, cells, reach)[1]

        good = np.tile(np.array([0, 1], np.int8), (1, 1, 4, 1))
        self.assertTrue(np.all(replay(good) == -1))
        self.assertTrue(np.all(replay(np.full_like(good, -1)) == 3))
        for text, index, value in (
            ("unavailable", (0, 0, 1, 0), 1),
            ("nonsplitting", (..., 1), 0),
            ("resumed", (..., 0), -1),
            ("illegal", (..., 0), 2),
        ):
            bad = good.copy()
            bad[index] = value
            with self.assertRaisesRegex(ValueError, text):
                replay(bad)


if __name__ == "__main__":
    unittest.main()

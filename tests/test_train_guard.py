"""仅测试归档读取和训练前的退出条件，禁止加载任何训练框架。"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train14


class TrainingGuard(unittest.TestCase):
    @patch.dict("sys.modules", {"torch": None, "ultralytics": None})
    def test_default_and_existing_runs_are_read_only(self):
        before = {p: p.stat().st_mtime_ns for p in train14.OUT.glob("*")}
        text = io.StringIO()
        with redirect_stdout(text):
            train14.main([])
            train14.main(["416"])
            train14.main(["512"])
        self.assertIn("46.33%", text.getvalue())
        self.assertEqual(text.getvalue().count("跳过训练"), 2)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in train14.OUT.glob("*")})

    @patch.dict("sys.modules", {"torch": None, "ultralytics": None})
    def test_missing_audit_and_interrupted_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(train14, "OUT", root), patch.object(train14, "DATA", root/"expanded"):
                with self.assertRaises(FileNotFoundError):
                    train14.main(["512"])
                (root/"s512").mkdir()
                with self.assertRaises(FileExistsError):
                    train14.main(["512"])
                self.assertEqual(list(root.iterdir()), [root/"s512"])

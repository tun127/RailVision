"""验证旧项目更新时的导入兼容及新进程启动，不要求安装外部权重。"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from check_env import check_workbench_imports


class StartupTest(unittest.TestCase):
    def test_legacy_import_and_approved_weights(self):
        # 旧版 clues.py 在模块顶层执行这条导入，不能等到用户点推理才发现错误。
        from preannotation import FLOOR, RG_SHA
        from railguard import DIGESTS, ORIGINAL, REPACKED
        from clues import suggestions
        self.assertEqual(RG_SHA, REPACKED)
        self.assertIn(RG_SHA, DIGESTS)
        hint = [0, .4, .5, .1, .1, FLOOR]
        for sha in (ORIGINAL, RG_SHA, "unknown"):
            row = dict(pred=[], state="已预标注",
                       run=dict(sha256=sha, conf=.30, weak_candidates=[hint]))
            self.assertEqual(suggestions(row, 3), [] if sha=="unknown" else [hint])

    def test_missing_clues_fails_before_browser(self):
        with patch.dict(sys.modules, {"clues":None}):
            with self.assertRaisesRegex(RuntimeError, "clues"):
                check_workbench_imports()

    def test_clean_process_without_optional_railguard(self):
        # 从空目录启动，避免测试进程已经导入的模块或旧图库掩盖问题。
        base = Path(__file__).resolve().parents[1]
        code = """
import sys
sys.path.insert(0,sys.argv[1])
from check_env import check_workbench_imports
check_workbench_imports()
from preannotation import FLOOR, RG_SHA, available
from detector import RAIL
assert not available(RAIL)
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-c", code, str(base)],
                cwd=tmp, capture_output=True, text=True, encoding="utf8", timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

"""离线验证默认权重、提示隔离、旧版回退和已审核图片保护。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import preannotation as ai
from clues import suggestions
from detector import RAIL, Detector
from store import Library, files


class PreannotationTest(unittest.TestCase):
    def test_default_and_custom_names(self):
        with patch.object(ai, "_verified", return_value=True), patch.object(ai, "RG", Path("models/rail_best.pt")):
            for demo in [True, False]:
                selected = ai.choices(RAIL, demo)
                self.assertEqual(selected[0], ai.RG)
                self.assertIn(ai.DUAL, selected)
            self.assertNotIn(ai.RG, ai.choices(RAIL[::-1]))
        with patch.object(ai, "_verified", return_value=False):
            self.assertEqual(ai.choices(RAIL)[0], ai.DUAL)
            self.assertNotIn(ai.RG, ai.choices(RAIL))
            self.assertIn(Path("models/rail_s512.pt"), ai.choices(RAIL))

    def test_reject_wrong_reserved_file(self):
        with tempfile.TemporaryDirectory() as path:
            fake = Path(path) / ai.RG.name
            fake.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                Detector(fake)

    def test_manual_or_imported_cannot_quick_run(self):
        with tempfile.TemporaryDirectory() as path:
            db = Library(path)
            try:
                sid = db.create("测试", RAIL)
                db.add(sid, files("sample/images/val_0010.jpg"))
                db.add(sid, files("sample/images/val_0000.jpg"))
                db.update(db.sample(sid, 2), [], confirm=True)
                for sid_img in [1, 2]:
                    row = db.sample(sid, sid_img)
                    ctx = dict(sid=sid, id=sid_img, rev=row["rev"])
                    self.assertTrue(row["human"])
                    with self.assertRaises(ValueError):
                        ai.annotate_one(db, ctx, ctx, lambda *a: self.fail("不可推理"))
                    self.assertEqual(db.sample(sid, sid_img), row)
            finally:
                db.db.close()

    @unittest.skipUnless(ai.available(RAIL), "未安装可选的 RailGuard 外部权重")
    def test_real_quick_and_hints(self):
        detector = Detector(ai.RG)
        with tempfile.TemporaryDirectory() as path:
            db = Library(path)
            try:
                sid = db.create("实测", RAIL)
                for n in (1, 8):
                    db.add(sid, files(f"sample/images/val_{n:04}.jpg"))
                for row in db.rows(sid):
                    ctx = dict(sid=sid, id=row["id"], rev=0)
                    expected, _ = detector.predict(db.image(row), .30, .50, 416)
                    ai.annotate_one(db, ctx, ctx, lambda *args: detector)
                    saved = db.sample(sid, row["id"])
                    self.assertEqual(expected, saved["pred"])
                    self.assertEqual(saved["run"]["conf"], .30)
                    self.assertEqual(saved["state"], "已预标注")
                    self.assertFalse(saved["human"])
                    with self.assertRaises(ValueError):
                        ai.annotate_one(db, ctx, ctx, lambda *args: detector)
                self.assertFalse(saved["pred"])
                weak = suggestions(saved, 3)
                self.assertTrue(weak and .20 <= weak[0][5] < .30)
                db.update(saved, [weak[0][:5]], origins=[0])
                updated = db.sample(sid, 2)
                self.assertFalse(updated["pred"])
                self.assertEqual(db.history(updated)[0]["data"]["adopted_hints"][0]["before_edit"], weak[0])
            finally:
                db.db.close()

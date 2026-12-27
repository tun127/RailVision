"""以归档四视图验证零预测辅助补标与机器证据分开保存。"""
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from clues import replay_review, suggestions
from detector import RAIL
from quality import inspect
from replay import replay_plan
from review_flow import apply_action
from store import Library, files
from triage import mandatory, totals


class ClueTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Library(Path(root.name))
        self.addCleanup(self.db.db.close)
        self.sid = self.db.create("补标", RAIL)
        self.db.add(self.sid, files("sample/images/val_0000.jpg"))
        (r, pred, run), = replay_plan(self.db.rows(self.sid), self.db.root)
        self.db.update(r, pred, run=run)
        self.r = self.db.sample(self.sid, 1)
        self.ctx = dict(id=1, rev=1, next=4, advance=True, sid=self.sid)

    def test_preview_does_not_label_or_depend_on_gt(self):
        r = self.r
        hints = suggestions(r, 3)
        self.assertEqual(len(hints), 1)
        self.assertTrue(.20 <= hints[0][5] < .30)
        self.assertEqual(hints, suggestions(dict(r, boxes=[[1,.5,.5,.4,.4]]), 3))
        self.assertTrue(mandatory(r))
        self.assertEqual(r["pred"], [])
        self.assertEqual(r["boxes"], [])
        rows = inspect([r])
        for hard in (False, True):
            with zipfile.ZipFile(io.BytesIO(self.db.export(rows, RAIL, hard))) as z:
                self.assertFalse(any(k.startswith("labels/") for k in z.namelist()))

    def test_skip_failed_nonzero_single_and_confirmed(self):
        r = self.r
        for changed in (dict(run={}), dict(run=dict(r["run"], failed=True)),
                        dict(run=dict(r["run"], views=[])), dict(run=dict(r["run"], conf=.20)),
                        dict(state="已确认"), dict(pred=suggestions(r,3))):
            self.assertEqual(suggestions(dict(r, **changed), 3), [])

    def test_confirm_after_edit_keeps_original_score(self):
        hint, = suggestions(self.r, 3)
        box = hint[:5]
        box[1] += .01
        event = dict(action="confirm", id=1, rev=1, boxes=[box], origins=[0])
        self.assertEqual(apply_action(self.db, self.ctx, event)[0], 4)
        current = self.db.sample(self.sid, 1)
        self.assertEqual(current["pred"], [])
        self.assertEqual(current["boxes"], [box])
        self.assertEqual(totals([current])["added"], 1)
        self.assertFalse(mandatory(current))
        history = self.db.history(current)
        self.assertEqual(history[0]["data"]["adopted_hints"][0]["before_edit"], hint)
        self.assertEqual(history[1]["data"]["run"]["views"], self.r["run"]["views"])
        with zipfile.ZipFile(io.BytesIO(self.db.export(inspect([current]), RAIL))) as z:
            self.assertEqual(len(z.read("labels/rv_000001.txt").split()), 5)

    def test_invalid_origin_does_not_write(self):
        for origins in ([-1], [1], [False], "0", [], [0, 0]):
            with self.assertRaises(ValueError):
                apply_action(self.db, self.ctx, dict(action="save", id=1, rev=1,
                             boxes=[[0,.4,.4,.2,.2]] * (2 if origins==[0,0] else 1), origins=origins))
        self.assertEqual(self.db.sample(self.sid, 1)["rev"], 1)

    def test_recompute_subset_from_views(self):
        report = replay_review()
        self.assertEqual(report, json.loads(Path("experiment/v14/clue_review.json").read_bytes()))
        self.assertEqual((report["images"], report["zero"], report["references"]), (96, 34, 34))
        target = next(v for v in report["floors"] if v["floor"] == .20)
        self.assertEqual([target[k] for k in ("with_hints","candidates","matched","unmatched","missed")],
                         [23, 29, 13, 16, 21])

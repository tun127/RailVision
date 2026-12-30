"""审核只用临时数据库，覆盖切图、并发修改、空标签和轻量索引。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from detector import RAIL
from quality import inspect
from review_flow import apply_action, neighbors
from store import Library, files


class ReviewFlowTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Library(tmp.name)
        self.addCleanup(self.db.db.close)
        self.sid = self.db.create("审核测试", RAIL)
        image = str(Path("sample/images/val_0001.jpg"))
        for _ in range(3):
            self.db.add(self.sid, files(image))
        self.context = dict(sid=self.sid, id=1, rev=0, prev=None, next=2, advance=True)
        self.event = dict(id=1, rev=0, action="confirm", boxes=[[1, .4, .5, .2, .1]])

    def test_batch_ids_and_dataset_isolation(self):
        image = str(Path("sample/images/val_0001.jpg"))
        ids = self.db.add_ids(self.sid, files(image))
        self.assertEqual(ids, [4])
        other = self.db.create("另一个图库", RAIL)
        self.db.remember_batch(self.sid, [self.db.sample(self.sid, k) for k in (4, 2)])
        self.db.remember_batch(self.sid, [])
        self.assertEqual(self.db.latest_batch(other), [])
        reopened = Library(self.db.root)
        self.addCleanup(reopened.db.close)
        self.assertEqual(reopened.latest_batch(self.sid), [4, 2])

    def test_independent_projects(self):
        import preannotation as ai
        image = str(Path("sample/images/val_0001.jpg"))
        ids, manual = self.db.add_manual(self.sid, files(image), "手标")
        self.assertFalse(ai.can_annotate(self.db.sample(self.sid, ids[0]), RAIL))
        self.db.remember_position(self.sid, manual, ids[0])
        for i in (1, 2):
            self.db.remember_batch(self.sid, [self.db.sample(self.sid, i)], "同名项目")
        self.db.rename_project(self.sid, manual, "人工检查")
        reopened = Library(self.db.root)
        self.addCleanup(reopened.db.close)
        tasks = reopened.projects(self.sid)
        self.assertEqual([p["ids"] for p in tasks], [[2], [1], ids])
        self.assertEqual(tasks[-1]["name"], "人工检查")
        self.assertEqual(tasks[-1]["current_image"], ids[0])
        self.assertEqual(reopened.latest_batch(self.sid), [2])
        self.assertIsNone(self.db.add_manual(self.sid, [("坏图.jpg", b"x", None)])[1])
        self.assertEqual(len(self.db.projects(self.sid)), 3)

    def test_index_preserves_duplicate_checks(self):
        index = self.db.review_index(self.sid)
        self.assertNotIn("boxes", index[0])
        full = inspect(self.db.rows(self.sid))
        current = self.db.sample(self.sid, 3)
        inspect(index[:2] + [current], only_id=3)
        self.assertEqual(current["issues"], full[2]["issues"])
        self.assertIn("完全重复", [tag for tag, _ in current["issues"]])

    def test_save_once_then_advance(self):
        target, _ = apply_action(self.db, self.context, self.event)
        self.assertEqual(target, 2)
        with self.assertRaises(ValueError):
            apply_action(self.db, self.context, self.event)
        row = self.db.sample(self.sid, 1)
        self.assertEqual(row["state"], "已确认")
        self.assertEqual(row["boxes"], self.event["boxes"])
        self.assertEqual(len(self.db.history(row)), 1)
        self.assertEqual(self.db.sample(self.sid, 2)["rev"], 0)

    def test_unchanged_confirmation_navigates_without_new_version(self):
        apply_action(self.db, self.context, self.event)
        context = dict(self.context, rev=1)
        event = dict(self.event, rev=1)
        for advance, target in [(True, 2), (False, 1)]:
            result, _ = apply_action(self.db, dict(context, advance=advance), event)
            self.assertEqual(result, target)
            self.assertEqual(self.db.sample(self.sid, 1)["rev"], 1)
        apply_action(self.db, context, dict(event, boxes=[[2, .4, .5, .2, .1]]))
        self.assertEqual(self.db.sample(self.sid, 1)["rev"], 2)

    def test_conflict_does_not_overwrite(self):
        self.db.update(self.db.sample(self.sid, 1), [[0, .5, .5, .3, .3]])
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            apply_action(self.db, self.context, self.event)
        self.assertEqual(self.db.sample(self.sid, 1)["boxes"][0][0], 0)
        with self.assertRaises(ValueError):
            self.db.sample(self.sid + 1, 1)

    def test_empty_and_invalid(self):
        for change in [
            dict(boxes=[]), dict(id=2), dict(action="unexpected"),
            dict(boxes=[[0, .5, .5, 0, .2]]), dict(boxes=[[0, float("nan"), .5, .1, .1]]),
            dict(boxes=[[0, .4, .5, .2, .1, .8]]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                apply_action(self.db, self.context, dict(self.event, **change))
        self.assertEqual(self.db.sample(self.sid, 1)["rev"], 0)
        action = dict(self.event, boxes=[], negative=True)
        apply_action(self.db, self.context, action)
        row = self.db.sample(self.sid, 1)
        self.assertEqual((row["state"], row["boxes"]), ("已确认", []))

    def test_manual_navigation_and_skip(self):
        for action, expected in [("prev", 1), ("next", 2)]:
            target, _ = apply_action(self.db, self.context, dict(self.event, action=action))
            self.assertEqual(target, expected)
        self.assertEqual(self.db.sample(self.sid, 1)["rev"], 0)
        self.db.update(self.db.sample(self.sid, 2), [], confirm=True)
        items = self.db.review_index(self.sid)
        self.assertEqual(neighbors(items, 0, True), (None, 3))
        self.assertEqual(neighbors(items, 2, True), (1, None))
        self.assertEqual(neighbors(items, 2, False), (2, None))

    def test_stay_when_disabled_or_last(self):
        for i, options in enumerate([dict(advance=False), dict(next=None)]):
            ctx = dict(self.context, rev=i, **options)
            action = dict(self.event, action="save", rev=i)
            self.assertEqual(apply_action(self.db, ctx, action)[0], 1)
        row = self.db.sample(self.sid, 1)
        self.assertEqual((row["state"], row["rev"]), ("待复核", 2))

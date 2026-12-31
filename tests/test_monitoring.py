"""视频回流的事务与隔离测试。手写记录仅用于边界条件，不代表推理输出。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from monitoring import history, import_events, imported_project, packages, read_events
from store import Library


class EventReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.lib = Library(root / "library")
        self.addCleanup(self.lib.db.close)
        self.names = ["a"]
        self.sid = self.lib.create("回流测试", self.names)
        self.folder = root / "events" / "one"
        self.folder.mkdir(parents=True)
        self.raw = (Path(__file__).resolve().parents[1] / "sample/images/val_0001.jpg").read_bytes()
        (self.folder / "shot.jpg").write_bytes(self.raw)
        self.model = {"names": self.names, "sha256": "1"*64}
        self.event = dict(image="shot.jpg", frame=1, seconds=.1, utc="unit",
                          classes=["a"], boxes=[[0,.5,.5,.3,.3,.8]], sha256="1"*64)

    def transfer(self, *events):
        return import_events(self.lib, self.sid, self.folder, events, [self.model])

    def test_import_rollback(self):
        with self.assertRaises(FileNotFoundError):
            self.transfer(self.event, dict(self.event, image="missing.jpg"))
        with self.assertRaises(ValueError):
            self.transfer(self.event, dict(self.event, sha256="2"*64))
        for table in ("projects", "event_imports", "samples", "history"):
            self.assertEqual(0, self.lib.db.execute("SELECT COUNT(*) FROM "+table).fetchone()[0])

    def test_reimport_after_human_review(self):
        pid = self.transfer(self.event)
        self.lib.rename_project(self.sid, pid, "已修正")
        i, = self.lib.projects(self.sid)[0]["ids"]
        self.lib.update(self.lib.sample(self.sid,i), [], confirm=True)
        self.assertEqual(pid, self.transfer(self.event))
        self.assertEqual(1, len(self.lib.projects(self.sid)))
        r = self.lib.sample(self.sid, i)
        self.assertTrue(r["human"])
        self.assertEqual(([],self.event["boxes"]), (r["boxes"],r["pred"]))
        sid = self.lib.create("另一库", self.names)
        self.assertIsNone(imported_project(self.lib, sid, self.folder))

    def test_stale_version_rolls_back_whole_batch(self):
        lib, sid = self.lib, self.sid
        i,j = lib.add_ids(sid, [("a.jpg",self.raw,None)] * 2)
        old = lib.sample(sid, j)
        lib.update(old, [], confirm=True)
        with self.assertRaisesRegex(ValueError,"刚被修改"):
            with lib.transaction():
                lib.update(lib.sample(sid,i), [], confirm=True)
                lib.update(old, [])
        self.assertEqual(0, lib.sample(sid,i)["rev"])
        self.assertEqual(1, lib.sample(sid,j)["rev"])

    def test_bad_log_and_manifest(self):
        for change in (dict(seconds=None), dict(image="../out.jpg"), dict(boxes=[[]])):
            (self.folder/"events.jsonl").write_text(json.dumps(dict(self.event,**change)))
            with self.assertRaises(ValueError):
                read_events(self.folder)
        (self.folder/"model.onnx").touch()
        (self.folder/"model.json").write_text(json.dumps(dict(self.model,task="detect",alerts=None)))
        self.assertEqual(([],["one"]), packages(self.folder.parent,self.names))

    def test_interrupted_session_keeps_owner(self):
        (self.folder/"metrics.json").write_text('{"frames":1,"events":0}')
        (self.folder/"session.json").write_text('{"sid":2,"names":["a"],"interrupted":true}')
        self.assertFalse(list(history(self.folder.parent,1,self.names)))
        self.assertEqual(1,len(list(history(self.folder.parent,2,self.names))))


if __name__ == "__main__":
    unittest.main()

import json
import io
import zipfile
import tempfile
import unittest
from pathlib import Path

from detector import RAIL
from consensus import explain, fuse
from quality import inspect, audit_pairs, pair, WEIGHTS
from triage import phase, review_label, mandatory, totals, select_cases
from study import point, sweep, recommend, breakdown
from store import Library, files


class V14(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lib=Library(tmp.name)
        self.addCleanup(self.lib.db.close)
        self.sid=self.lib.create("版本测试",RAIL)
        self.lib.add(self.sid,files("sample/images/val_0001.jpg"))
        self.b=[2,.5,.5,.2,.2]

    def row(self):
        return inspect(self.lib.rows(self.sid))[0]

    def test_empty_queue_export(self):
        db=self.lib
        self.assertEqual(phase(self.row()),"尚未推理")
        db.failure(self.row(),ValueError(),"n")
        self.assertEqual(phase(self.row()),"推理失败")
        self.assertFalse(mandatory(self.row()))
        db.update(self.row(),[],run={"method":"s"})
        self.assertTrue(mandatory(self.row()))
        for hard in [False,True]:
            z=zipfile.ZipFile(io.BytesIO(db.export([self.row()],RAIL,hard)))
            self.assertNotIn("labels/rv_000001.txt",z.namelist())
        db.update(self.row(),[],confirm=True)
        db.update(self.row(),[],run={"method":"n"})
        self.assertFalse(mandatory(self.row()))
        self.assertEqual(review_label(self.row()),"人工确认负样本")
        z=zipfile.ZipFile(io.BytesIO(db.export([self.row()],RAIL)))
        self.assertEqual(z.read("labels/rv_000001.txt"),b"")
        self.assertEqual(totals([self.row()])["negatives"],1)
        self.assertEqual(len(db.history(self.row())),4)

    def test_repair_preserved(self):
        db=self.lib
        db.update(self.row(),[],run={"method":"s"})
        db.update(self.row(),[self.b])
        self.assertTrue(mandatory(self.row()))
        db.update(self.row(),[self.b],True)
        db.update(self.row(),[],run={"method":"n"})
        self.assertEqual(totals([self.row()])["added"],1)
        db.update(self.row(),[self.b+[.6]],run={"method":"s"})
        self.assertEqual(phase(self.row()),"成功有框")
        self.assertEqual(self.row()["added"],1)
        db.update(self.row(),[],True)
        self.assertEqual(self.row()["added"],0)
        self.assertEqual(len(db.history(self.row())),6)

    def test_imported_box_not_counted(self):
        self.lib.add(self.sid,files("sample/images/val_0011.jpg"))
        r=self.lib.rows(self.sid)[1]
        self.lib.update(r,[],run={"method":"s"})
        self.lib.update(self.lib.rows(self.sid)[1],r["boxes"],True)
        self.assertEqual(self.lib.rows(self.sid)[1]["added"],0)

    def test_dense_assignment(self):
        box=lambda x,c=0:[c,x,.5,.30,.15]
        p,g=[box(.39),box(.22)],[box(.35),box(.54)]
        self.assertEqual(len(list(pair(p,g,.1))),1)
        self.assertEqual(len(audit_pairs(p,g)),2)
        self.assertEqual(len(audit_pairs(p,[g[0]])),1)
        self.assertEqual(len(audit_pairs([p[0]],g)),1)
        self.assertEqual(audit_pairs(p,[]),[])
        self.assertEqual(len(audit_pairs([box(.3,1)],[box(.3)])),1)
        self.assertEqual(len(audit_pairs([box(.2)],[box(.85)])),0)

    def test_duplicate_pred(self):
        self.lib.update(self.row(),[self.b],True)
        self.lib.update(self.row(),[self.b+[.85], self.b+[.81]],run={"method":"s"})
        tags={x[0] for x in self.row()["issues"]}
        self.assertIn("重复预测",tags)
        self.assertNotIn("疑似漏标",tags)

    def test_explain(self):
        a=self.b+[.8]
        b=[0,*a[1:5],.7]
        views=[[a,a],[b],[],[a]]
        e=explain(views)[0]
        self.assertEqual(e["box"],fuse(views)[0])
        self.assertEqual(e["support"],2)
        self.assertAlmostEqual(e["box"][5],.4)
        self.assertIn("类别分歧",e["flags"])
        self.assertIn("增强不一致",e["flags"])
        self.assertEqual(explain([[a]]*4)[0]["flags"],["多模型一致"])
        self.assertIn("单模型独占",explain([[a],[a],[],[]])[0]["flags"])

    def test_thresholds(self):
        report=json.loads(Path("experiment/strong/both.json").read_bytes())
        current=point(report,.30)
        self.assertEqual([current[k] for k in ("TP","FP","FN","zero")],[39,27,57,34])
        curve=sweep(report)
        self.assertFalse(recommend(curve,1))
        self.assertTrue(recommend(curve,.4))
        self.assertLessEqual(point(report,.30,.8)["Recall"],current["Recall"])
        details=breakdown(report,.30)
        self.assertEqual(sum(c["FN"] for c in details["classes"]),57)
        self.assertEqual(len(details["errors"]),84)

    def test_diversity(self):
        self.assertEqual(sum(WEIGHTS.values()),100)
        self.assertTrue(self.row()["unknown"])
        self.lib.add(self.sid,files("sample/images/val_0001.jpg"))
        rows=inspect(self.lib.rows(self.sid))
        self.assertEqual(len(select_cases(rows,2)),1)
        self.assertEqual(len(select_cases(rows,2,None)),2)
        self.assertTrue(all(0<=r["score"]<=100 for r in rows))

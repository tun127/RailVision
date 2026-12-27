"""对照独立生成的实验记录，防止图表与真实结果漂移。"""
import unittest
from pathlib import Path
import hashlib
from study import load, point, recommend, sweep, METHODS, DUAL, breakdown
from consensus import fuse
from deployment import compare
from triage import totals


class Evidence(unittest.TestCase):
    def test_ablation(self):
        records=load("ablation.json")
        predictions=load("predictions.json")
        self.assertEqual(set(records["methods"]),set(METHODS))
        ref=[(c["name"],c["gt"]) for c in predictions["s"]["cases"]]
        for k,report in predictions.items():
            self.assertEqual([(c["name"],c["gt"]) for c in report["cases"]],ref)
            self.assertTrue(all(x[0].startswith("val_") for x in ref))
            self.assertEqual(records["methods"][k]["common"],point(report,.3))
            self.assertEqual(records["methods"][k]["best"],recommend(sweep(report),0)["平衡"])
            self.assertEqual(len(records["methods"][k]["timing"]),96)

    def test_votes_and_strata(self):
        r=load("predictions.json")[DUAL]
        for c in r["cases"]:
            self.assertEqual(c["pred"],fuse(c["views"]))
        results=breakdown(r,.3)
        self.assertEqual(results,load("ablation.json")["methods"][DUAL]["detail"])
        self.assertEqual(sum(x["GT"] for x in results["groups"][:2]),96)

    def test_backend(self):
        report=load("benchmark.json")
        self.assertGreaterEqual(report["warmup"],20)
        for item in report["models"].values():
            self.assertTrue({"torch_cpu","ort_cpu"}<=set(item["runs"]))
            for record in item["runs"].values():
                self.assertGreaterEqual(len(record["ms"]),100)
                self.assertAlmostEqual(record["fps"]*record["total"]["mean"],1000)
        self.assertIsNone(compare([[]],[[]])["agreement"])
        self.assertIsNone(totals([])["ratio"])

    def test_training(self):
        a,b=load("s416.json"),load("s512.json")
        self.assertEqual(a["initial"],b["initial"])
        self.assertEqual(dict(a["config"],imgsz=512),b["config"])
        model=load("verify512.json")["rail_s512"]
        self.assertEqual(model["sha256"],hashlib.sha256(Path("models/rail_s512.pt").read_bytes()).hexdigest())
        self.assertAlmostEqual(b["512"]["map50"],model["512"]["map50"],places=5)

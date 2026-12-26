"""重放标准验证集上的候选框。级联使用固定阈值分类计数，不借用 YOLO 的 mAP。"""

from pathlib import Path
import json
import torch
from cascade import LocalReview, apply_review
from store import decode
from evaluation import metrics


def summarize(report):
    for threshold in [0.20, 0.25, 0.30, 0.32, 0.35, 0.40, 0.45, 0.50]:
        s, cm, cases = metrics(report, threshold)
        print(
            threshold,
            s["TP"],
            s["FP"],
            s["FN"],
            round(s["Precision"], 3),
            round(s["Recall"], 3),
            round(s["F1"], 3),
            "wrong",
            sum(c["wrong"] for c in cases),
        )


if __name__ == "__main__":
    local = LocalReview("cuda:0" if torch.cuda.is_available() else "cpu")
    for d in ("strong", "refined"):
        folder = Path("experiment", d)
        report = json.loads((folder / "report.json").read_text())
        print(d, "direct")
        summarize(report)
        cases = []
        for c in report["cases"]:
            img = decode((Path("experiment/val") / c["name"]).read_bytes())
            probs = local.predict(img, c["pred"])
            pred, trace = apply_review(c["pred"], probs)
            cases.append(dict(name=c["name"], gt=c["gt"], pred=pred, trace=trace))
        run = dict(
            sha256=report["sha256"], classifier=local.sha, names=report["names"], cases=cases
        )
        print(d, "cascade")
        summarize(run)
        (folder / "review.json").write_text(json.dumps(run, indent=2))

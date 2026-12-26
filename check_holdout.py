"""不在此子集上选参数。只对比已锁定的工作点。"""

from pathlib import Path
import json

from detector import Detector
from consensus import Consensus
from quality import parse
from evaluation import metrics
from store import decode


def main():
    folder = Path("experiment/holdout")
    s = Detector("models/rail_s.pt")
    n = Detector("models/rail_refined.pt")
    combo = Consensus([s, n])
    result = {}
    for mode, model, conf in [("refined", n, 0.25), ("strong", s, 0.25), ("combo", combo, 0.30)]:
        cases = []
        for p in sorted((folder / "images/test").glob("*.jpg")):
            labels, errors = parse(
                (folder / "labels/test" / p.with_suffix(".txt").name).read_text(), 3
            )
            assert not errors
            pred, meta = model.predict(decode(p.read_bytes()), conf=conf, iou=0.50, size=416)
            cases.append(dict(name=p.name, gt=labels, pred=pred, ms=meta["ms"]))
        report = dict(cases=cases, names=model.names, conf=conf)
        report["metrics"] = metrics(report, conf)[0]
        print(mode, report["metrics"])
        result[mode] = report
    (folder / "check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""重新验证已训练的 best.pt，保留逐图预测，供离线调整阈值。"""

import json
import shutil
import sys
from pathlib import Path

from detector import Detector, BASE, RAIL
from store import decode
from quality import parse


def collect(run, refined=False, strong=False):
    from ultralytics.data import utils

    utils.check_font = lambda *args, **kwargs: None
    out = BASE / "experiment"
    if strong:
        out = out / "strong"
    elif refined:
        out = out / "refined"
    out.mkdir(parents=True, exist_ok=True)
    model = Detector(run / "weights/best.pt")
    assert model.names == RAIL
    val = model.model.val(
        data=str(BASE / "dataset/data.yaml"),
        imgsz=416,
        batch=16,
        workers=0,
        device=model.device,
        plots=False,
        conf=0.001,
        iou=0.7,
        half=False,
        verbose=False,
        project=str(BASE / "runs"),
        name="check",
    )
    report = dict(
        sha256=model.sha,
        device=model.device,
        map50=val.box.map50,
        map=val.box.map,
        per_class=val.box.maps.tolist(),
        names=model.names,
        cases=[],
    )
    for path in sorted(Path("dataset/images/val").glob("*.jpg")):
        txt = (Path("dataset/labels/val") / (path.stem + ".txt")).read_text()
        gt, errors = parse(txt, len(RAIL))
        assert not errors
        pred, meta = model.predict(decode(path.read_bytes()), conf=0.01, iou=0.5, size=416)
        report["cases"].append(dict(name=path.name, gt=gt, pred=pred, ms=meta["ms"]))
    assert len(report["cases"]) == 96
    if not (refined or strong):
        shutil.copytree("dataset/images/val", out / "val", dirs_exist_ok=True)
    target = "rail_s.pt" if strong else ("rail_refined.pt" if refined else "rail_best.pt")
    shutil.copyfile(run / "weights/best.pt", BASE / "models" / target)
    shutil.copyfile(run / "results.csv", out / "results.csv")
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from evaluation import metrics

    print("Validation mAP", report["map50"], report["map"])
    print("Fixed conf", metrics(report, 0.25)[:2])


if __name__ == "__main__":
    collect(
        Path(sys.argv[1] if len(sys.argv) > 1 else "runs/rail"),
        "--refined" in sys.argv,
        "--strong" in sys.argv,
    )

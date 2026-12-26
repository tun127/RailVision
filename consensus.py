"""跨模型与镜像的一致性评分。同一视图对同一空间区域最多投一票。"""

import time
from pathlib import Path
import cv2

from detector import Detector
from quality import iou


def fuse(views, nc=3):
    candidates = sorted(
        ((b[5], v, b) for v, boxes in enumerate(views) for b in boxes), key=lambda x: -x[0]
    )
    groups = []
    for _, v, b in candidates:
        score, idx = max(((iou(b, g[0]), k) for k, g in enumerate(groups)), default=(0, -1))
        if score < 0.50:
            groups.append((b, {v: b}))
        elif v not in groups[idx][1]:
            groups[idx][1][v] = b
    result = []
    for _, members in groups:
        votes = [0.0] * nc
        for b in members.values():
            votes[b[0]] += b[5]
        cls = max(range(nc), key=votes.__getitem__)
        chosen = [b for b in members.values() if b[0] == cls]
        coords = [sum(b[5] * b[i] for b in chosen) / votes[cls] for i in range(1, 5)]
        result.append([cls, *coords, votes[cls] / len(views)])
    return sorted(result, key=lambda x: -x[-1])


class Consensus:
    def __init__(self, models):
        self.models = models
        self.names = models[0].names
        if not all(m.names == self.names for m in models):
            raise ValueError("模型类别不一致")

    def predict(self, image, conf=0.2, iou=0.5, size=416):
        start = time.perf_counter()
        views = []
        cost = 0
        for model in self.models:
            for flip in (False, True):
                boxes, meta = model.predict(
                    cv2.flip(image, 1) if flip else image, conf=0.01, iou=iou, size=size
                )
                if flip:
                    for b in boxes:
                        b[1] = 1 - b[1]
                views.append(boxes)
                cost += meta["network_ms"]
        pred = [b for b in fuse(views, len(self.names)) if b[-1] >= conf]
        meta.update(
            model="双模型复核",
            conf=conf,
            network_ms=round(cost, 2),
            ms=round((time.perf_counter() - start) * 1000, 2),
            models={m.path.name: m.sha for m in self.models},
            views=views,
        )
        meta.pop("sha256", None)
        return pred, meta


if __name__ == "__main__":
    import json
    from store import decode
    from validate_review import summarize

    folder = Path("experiment/strong")
    examples = json.loads((folder / "report.json").read_text())["cases"]
    models = [Detector(f"models/{m}.pt") for m in ("rail_s", "rail_refined")]
    ensemble = Consensus(models)
    reports = {
        mode: dict(names=ensemble.names, cases=[]) for mode in ("mirror", "ensemble", "both")
    }
    for item in examples:
        img = decode((Path("experiment/val") / item["name"]).read_bytes())
        _, meta = ensemble.predict(img)
        views = meta["views"]
        for mode, indices in [("mirror", [0, 1]), ("ensemble", [0, 2]), ("both", [0, 1, 2, 3])]:
            pred = fuse([views[k] for k in indices])
            reports[mode]["cases"].append(dict(name=item["name"], gt=item["gt"], pred=pred))
    for mode, report in reports.items():
        print(mode)
        summarize(report)
        (folder / (mode + ".json")).write_text(json.dumps(report, indent=2))

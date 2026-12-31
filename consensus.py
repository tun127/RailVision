"""跨模型与镜像的一致性评分。同一视图对同一空间区域最多投一票。"""

import time
from pathlib import Path
import cv2

from detector import Detector
from quality import iou


def explain(views, nc=3):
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
        final = [cls, *coords, votes[cls] / len(views)]
        # 四视图顺序固定，0/1 为 s，2/3 为 n，奇数为还原后的翻转图。
        flags = []
        if sum(v > 0 for v in votes) > 1:
            flags.append("类别分歧")
        if any(iou(a,b)<.65 for a in members.values() for b in members.values()):
            flags.append("位置分歧")
        if len(views)==4:
            if len({k//2 for k in members}) == 1:
                flags.append("单模型独占")
            for k in (0,2):
                a,b = members.get(k), members.get(k+1)
                if (a is None) != (b is None) or (a and b and (a[0]!=b[0] or iou(a,b)<.65)):
                    flags.append("增强不一致")
                    break
            if not flags:
                flags.append("多模型一致")
        result.append(dict(box=final, votes=votes, support=len(chosen), flags=flags,
                           members=[dict(view=k, raw=b) for k,b in members.items()]))
    return sorted(result, key=lambda x: -x["box"][-1])


def fuse(views, nc=3):
    return [x["box"] for x in explain(views, nc)]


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
        trace = [x for x in explain(views, len(self.names)) if x["box"][5]>=conf]
        pred = [x["box"] for x in trace]
        meta.update(
            model="双模型复核",
            conf=conf,
            network_ms=round(cost, 2),
            ms=round((time.perf_counter() - start) * 1000, 2),
            models={m.path.name: m.sha for m in self.models},
            views=views, trace=trace, raw_conf=.01, cluster=.5,
            sources=[dict(model=m.path.name, flip=f) for m in self.models for f in (False,True)],
        )
        meta.pop("shapes",None)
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

"""回放已归档的四视图输出。只由演示副本的入口调用，不加载权重。"""
import hashlib
import json
from pathlib import Path

from consensus import explain
from detector import BASE, RAIL

METHOD = "s + n + TTA"
WEIGHTS = ("rail_s.pt", "rail_refined.pt")


def replay_plan(rows, library_root, project=BASE):
    """先核对整个批次，再写入。只处理未被操作过的公开图片，不将 GT 送给工作台。"""
    folder = project / "experiment"
    data = json.loads((folder / "v14/predictions.json").read_bytes())[METHOD]
    meta = json.loads((folder / "v14/ablation.json").read_bytes())
    if data["names"] != RAIL or meta["size"] != 416 or meta["nms"] != .5:
        raise ValueError("回放记录与演示配置不一致")
    lookup = {case["name"]: case for case in data["cases"]}
    plan = []
    for row in rows:
        if row["rev"] or row["run"] or row["state"] == "已确认":
            continue
        name = Path(row["source"]).name
        if name not in lookup:
            raise ValueError(f"{name} 未收录在验证记录中")
        # 同名图片也必须核对内容，防止把历史预测套到已经替换过的图片上。
        digest = hashlib.sha256((folder / "val" / name).read_bytes()).hexdigest()
        asset = library_root / row["asset"]
        if row["info"]["sha"] != digest or hashlib.sha256(asset.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} 与公开验证图内容不一致，已取消回放")
        case = lookup[name]
        views = case["views"]
        trace = explain(views, len(RAIL))
        if len(views) != 4 or [x["box"] for x in trace] != case["pred"]:
            raise ValueError(f"{name} 的融合结果与归档不符")
        trace = [x for x in trace if x["box"][5] >= .30]
        run = dict(model="双模型复核", replay=True, record="v14/predictions.json",
                   models={m: meta["source"][m] for m in WEIGHTS},
                   sources=[dict(model=m, flip=f) for m in WEIGHTS for f in (False, True)],
                   size=416, conf=.30, iou=.50, cluster=.50, raw_conf=.01,
                   views=views, trace=trace)
        plan.append((row, [x["box"] for x in trace], run))
    return plan

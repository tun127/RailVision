"""钢轨工作区的模型选择与预标注。只用已在本机复测过的外部权重。"""
import hashlib
from functools import lru_cache
from pathlib import Path

from detector import RAIL
from railguard import FILE as RG, DIGESTS, REPACKED

# 1.4 的 clues.py 和 offline_demo.py 仍引用这个名称，值对应当时的本地权重。
# 2.0 的加载与校验继续使用 DIGESTS，同时支持已核对的原版和重新打包版。
RG_SHA = REPACKED

DUAL = "双模型复核"
PAIR = [Path("models/rail_s.pt"), Path("models/rail_refined.pt")]
RG_CONF = .30
FLOOR = .20


@lru_cache(maxsize=4)
def _verified(path, mtime, size):
    return hashlib.sha256(path.read_bytes()).hexdigest() in DIGESTS


def available(names):
    if names != RAIL:
        return False
    try:
        stat = RG.stat()
        return _verified(RG.resolve(), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False


def choices(names, demo=False):
    # 顺序只影响首次默认值，用户可在检测页手动选择其他权重。
    options = [RG] if available(names) else []
    if names == RAIL and all(p.is_file() for p in PAIR):
        options.append(DUAL)
    paths = PAIR if demo else sorted(RG.parent.glob("*.pt"))
    options.extend(p for p in paths if p.is_file() and p != RG)
    return options


def can_annotate(row, names):
    return (not row["info"].get("manual") and not row["human"] and row["state"] == "未标注"
            and not row["boxes"] and row["info"]["width"] and available(names))


def predict(det, image, conf, nms, size):
    if getattr(det, "sha", None) not in DIGESTS:
        return det.predict(image, conf, nms, size)
    if det.names != RAIL:
        raise ValueError("RailGuard 类别字典不匹配")
    # 一次前向。只把达到用户阈值的目标用作预标注，空图单独提供待核查线索。
    raw, run = det.predict(image, min(conf, FLOOR), nms, size)
    boxes = [p for p in raw if p[5] > conf]
    if "shapes" in run:
        run["shapes"]=[{} for _ in boxes]
    run.update(conf=conf, source="SinghDevansh-2006/RailGuard", candidate_floor=min(conf, FLOOR))
    if not boxes and conf > FLOOR:
        run["weak_candidates"] = [p for p in raw if FLOOR <= p[5] < conf]
    return boxes, run


def annotate_one(lib, context, event, loader):
    """画布快捷动作只处理当前版本的未标注图，拒绝覆盖导入或人工记录。"""
    sid = context["sid"]
    row = lib.sample(sid, context["id"])
    if (event.get("id"), event.get("rev")) != (row["id"], row["rev"]) or row["rev"] != context["rev"]:
        raise ValueError("图片已变化，请核对后重试")
    if not can_annotate(row, lib.sets()[sid][1]):
        raise ValueError("当前图片不可快速预标注，请在批量检测中核对模型和图片状态")
    det = loader(str(RG.resolve()), RG.stat().st_mtime_ns)
    if det.sha not in DIGESTS:
        raise ValueError("RailGuard 权重版本不符")
    boxes, run = predict(det, lib.image(row), RG_CONF, .50, 416)
    lib.update(row, boxes, run=run)
    note = f"生成 {len(boxes)} 个预标注框" if boxes else "未检出目标，请人工检查全图"
    return row["id"], "RailGuard · " + note

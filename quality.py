"""所有框用 [类别, cx, cy, w, h]，原始预测末尾另带 confidence。"""

import hashlib
import math
from itertools import combinations

import cv2
import numpy as np

DEFAULT = dict(
    blur=50,
    dark=40,
    bright=220,
    short=256,
    near=5,
    overlap=0.75,
    small=0.0025,
    dense=3,
    low=0.4,
    high=0.7,
    match=0.5,
)
WEIGHTS = {"人机分歧": 25, "模型分歧": 20, "低置信度": 15, "增强不稳": 15,
           "小目标或密集": 10, "图像异常": 10, "高重叠": 5}
IMAGE_TAGS = {"图片损坏", "完全重复", "近似重复", "疑似模糊", "亮度异常", "分辨率异常"}
BLOCK = {"图片损坏", "类别异常", "宽高非法", "坐标越界", "格式异常", "重复框", "标签缺失"}


def corners(b):
    _, x, y, w, h = b[:5]
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b):
    x, y, r, s = corners(a)
    u, v, t, z = corners(b)
    inter = max(0, min(r, t) - max(x, u)) * max(0, min(s, z) - max(y, v))
    return inter / max(1e-12, a[3] * a[4] + b[3] * b[4] - inter)


def parse(txt, nc):
    boxes, issues = [], []
    if txt is None:
        return [], [["标签缺失", "未提供 TXT，需人工确认是否为负样本"]]
    for i, line in enumerate(txt.splitlines(), 1):
        if not line.strip():
            continue
        loc = f"第 {i} 行"
        try:
            b = list(map(float, line.split()))
            if len(b) != 5 or not all(map(math.isfinite, b)):
                raise ValueError
        except ValueError:
            issues.append(["格式异常", loc])
            continue
        errors = []
        if not b[0].is_integer() or not 0 <= b[0] < nc:
            errors.append("类别异常")
        if min(b[3:]) <= 0 or max(b[3:]) > 1:
            errors.append("宽高非法")
        if min(corners(b)) < -1e-6 or max(corners(b)) > 1 + 1e-6:
            errors.append("坐标越界")
        if errors:
            issues.extend([[e, loc] for e in errors])
        else:
            boxes.append([int(b[0]), *b[1:]])
    return boxes, issues


def yolo(boxes):
    return "".join(" ".join(map(str, b[:5])) + "\n" for b in boxes)


def phash(gray):
    # DCT 左上角是低频结构，用中位数划分 64 位指纹
    tiny = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(tiny.astype(np.float32))[:8, :8]
    return int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")


def features(raw, image):
    info = dict(sha=hashlib.sha256(raw).hexdigest(), width=0, height=0)
    if image is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        info.update(
            width=gray.shape[1],
            height=gray.shape[0],
            ph=phash(gray),
            blur=round(cv2.Laplacian(gray, cv2.CV_64F).var(), 2),
            light=round(gray.mean(), 2),
        )
    return info


def pair(pred, gt, threshold, same=False):
    """按 IoU 降序一对一配对，同一真值最多被占用一次。"""
    candidates = [
        (iou(p, g), i, j)
        for i, p in enumerate(pred)
        for j, g in enumerate(gt)
        if not same or p[0] == g[0]
    ]
    used, taken = set(), set()
    for v, i, j in sorted(candidates, reverse=True):
        if v < threshold:
            break
        if i not in used and j not in taken:
            used.add(i)
            taken.add(j)
            yield i, j, v


def audit_pairs(pred, gt, threshold=.1):
    """质检先最大化合法配对数，再最大化总 IoU。错类仍可配对。"""
    from scipy.optimize import linear_sum_assignment
    if not pred or not gt:
        return []
    overlap = np.array([[iou(p, g) for g in gt] for p in pred])
    valid = overlap >= threshold
    score = np.where(valid, min(overlap.shape) + 1 + overlap, 0.)
    a, b = linear_sum_assignment(score, maximize=True)
    return [(int(i), int(j), float(overlap[i,j])) for i,j in zip(a,b) if valid[i,j]]


class HashIndex:
    """汉明距离 BK 树。三角不等式剪枝，同指纹只保留首个样本。"""
    def __init__(self, radius):
        self.radius = radius
        self.tree = None

    def add(self, h, idx):
        if self.tree is None:
            self.tree = (h,idx,{})
            return
        node = self.tree
        while True:
            d = (node[0]^h).bit_count()
            if not d:
                return
            if d not in node[2]:
                node[2][d]=(h,idx,{})
                return
            node = node[2][d]

    def matches(self,h):
        stack = [self.tree] if self.tree else []
        while stack:
            other,idx,children = stack.pop()
            d = (h^other).bit_count()
            if d<=self.radius:
                yield d,idx
            stack.extend(child for edge,child in children.items() if abs(d-edge)<=self.radius)


def inspect(rows, cfg=DEFAULT, weights=WEIGHTS, only_id=None):
    from triage import phase, mandatory
    seen, hashes = {}, HashIndex(cfg["near"])
    for r in rows:
        f = r["info"]
        # 审核时只需当前图的质检结果，前图仅用于重复比对，避免每次切图都跑全库两两比较。
        if only_id is not None and r["id"] != only_id:
            if f["width"] and f["sha"] not in seen:
                seen[f["sha"]] = r["id"]
                hashes.add(f["ph"], r["id"])
            continue
        boxes, pred = r["boxes"], r["pred"]
        issues = list(r["errors"])

        def flag(tag, reason):
            issues.append([tag, reason])

        if not f["width"]:
            flag("图片损坏", "解码失败")
        else:
            if f["sha"] in seen:
                flag("完全重复", f'同 #{seen[f["sha"]]}')
            else:
                dist, ref = min(
                    hashes.matches(f["ph"]), default=(65, 0)
                )
                if dist <= cfg["near"]:
                    flag("近似重复", f"与 #{ref} 汉明距离 {dist}")
                hashes.add(f["ph"], r["id"])
                seen[f["sha"]] = r["id"]
            if f["blur"] < cfg["blur"]:
                flag("疑似模糊", f'拉普拉斯方差 {f["blur"]}')
            if not cfg["dark"] <= f["light"] <= cfg["bright"]:
                flag("亮度异常", f'灰度均值 {f["light"]}')
            if min(f["width"], f["height"]) < cfg["short"]:
                flag("分辨率异常", f'{f["width"]} × {f["height"]}')
        if f.get("roi"):
            roi = f["roi"]
            if roi["blur"]<cfg["blur"]:
                flag("疑似模糊","ROI 局部清晰度过低")
            if roi["light"]<cfg["dark"] or roi["dark"]>.5:
                flag("亮度异常","ROI 欠曝")
            if roi["light"]>cfg["bright"] or roi["bright"]>.5:
                flag("亮度异常","ROI 过曝")
        tiny = 0
        for i, b in enumerate(boxes, 1):
            if b[3] * b[4] < cfg["small"]:
                tiny += 1
                flag("小目标", f"框 {i} · 面积占比 {b[3]*b[4]:.3%}")
        shapes = f.get("shapes") or [{} for _ in boxes]
        for (i, a), (j, b) in combinations(enumerate(boxes, 1), 2):
            v = iou(a, b)
            same_shape = all(shapes[i-1].get(k)==shapes[j-1].get(k) for k in ("polygon","pose"))
            if v >= cfg["overlap"] or v >= 0.999:
                flag(
                    "重复框" if same_shape and v >= 0.999 and a[0] == b[0] else "高重叠",
                    f"框 {i} / {j} · IoU {v:.3f}",
                )
        for i, p in enumerate(pred, 1):
            if p[5] < cfg["low"]:
                flag("低置信度", f"预测 {i} · {p[5]:.2%}")
        # 模型自己的候选不能当真值。空标签只提示冲突，绝不自动改写。
        status = phase(r)
        if mandatory(r):
            flag("未检出目标待复核", "请补框或明确确认无目标")
        if status == "推理失败":
            flag("推理失败", r["run"]["error"])
        trace = r["run"].get("trace")
        if trace is None and len(r["run"].get("views", [])) == 4:
            # 1.3 旧库只保存视图。按原阈值还原，保持审计兼容。
            from consensus import explain
            views = r["run"]["views"]
            nc = max((b[0]+1 for v in views for b in v), default=1)
            trace = [x for x in explain(views, nc) if x["box"][5] >= r["run"]["conf"]]
        evidence = {t for x in trace or [] for t in x["flags"]}
        for t in sorted(evidence - {"多模型一致"}):
            flag(t, "可在「模型评估 → 模型对比 → 双模型如何选框」查看")
        if r["human"] and status.startswith("成功") and not r["errors"]:
            used, taken = set(), set()
            for i, j, v in audit_pairs(pred, boxes):
                used.add(i)
                taken.add(j)
                detail = f"预测 {i+1} / 框 {j+1} · IoU {v:.2f}"
                if pred[i][0] != boxes[j][0]:
                    flag("疑似错标", detail)
                if v < cfg["match"]:
                    flag("疑似定位偏差", detail)
            for i, p in enumerate(pred):
                if i not in used and p[5] >= cfg["high"]:
                    duplicate = any(iou(p,pred[k]) >= .85 and p[0]==pred[k][0] for k in used)
                    tag = "重复预测" if duplicate else ("疑似漏标" if boxes else "负样本分歧")
                    flag(tag, f"预测 {i+1} · {p[5]:.2%}，人工判断")
            for j in set(range(len(boxes))) - taken:
                flag("模型未命中", f"框 {j+1}，核对模型与标签")
        tags = {x[0] for x in issues}
        factors = {
            "低置信度": "低置信度" in tags,
            "人机分歧": bool(
                tags & {"疑似错标", "疑似定位偏差", "疑似漏标", "负样本分歧", "模型未命中"}
            ),
            "模型分歧": bool(tags & {"类别分歧", "位置分歧", "单模型独占"}),
            "增强不稳": "增强不一致" in tags,
            "高重叠": bool(tags & {"高重叠", "重复框", "重复预测"}),
            "小目标或密集": bool(tiny or len(boxes) >= cfg["dense"]),
            "图像异常": bool(tags & IMAGE_TAGS),
        }
        total = sum(weights.values())
        if total <= 0 or min(weights.values()) < 0:
            raise ValueError("权重须非负且至少一项大于零")
        reasons = {k: round(100*weights[k]/total, 2) for k, v in factors.items() if v}
        r["unknown"] = status in ("尚未推理", "推理失败", "成功无框")
        r.update(
            issues=issues, reasons=reasons, score=min(100,round(sum(reasons.values()),2)),
            blocked=bool(tags & BLOCK) or mandatory(r)
        )
        if only_id is not None:
            break
    return rows

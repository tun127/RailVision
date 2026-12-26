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
WEIGHTS = {"低置信度": 20, "人机分歧": 35, "高重叠": 15, "小目标密集": 15, "图像异常": 15}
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


def inspect(rows, cfg=DEFAULT, weights=WEIGHTS, only_id=None):
    seen, hashes = {}, []
    for r in rows:
        f = r["info"]
        # 审核时只需当前图的质检结果，前图仅用于重复比对，避免每次切图都跑全库两两比较。
        if only_id is not None and r["id"] != only_id:
            if f["width"] and f["sha"] not in seen:
                seen[f["sha"]] = r["id"]
                hashes.append((f["ph"], r["id"]))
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
                    (((f["ph"] ^ h).bit_count(), k) for h, k in hashes), default=(65, 0)
                )
                if dist <= cfg["near"]:
                    flag("近似重复", f"与 #{ref} 汉明距离 {dist}")
                hashes.append((f["ph"], r["id"]))
                seen[f["sha"]] = r["id"]
            if f["blur"] < cfg["blur"]:
                flag("疑似模糊", f'拉普拉斯方差 {f["blur"]}')
            if not cfg["dark"] <= f["light"] <= cfg["bright"]:
                flag("亮度异常", f'灰度均值 {f["light"]}')
            if min(f["width"], f["height"]) < cfg["short"]:
                flag("分辨率异常", f'{f["width"]} × {f["height"]}')
        tiny = 0
        for i, b in enumerate(boxes, 1):
            if b[3] * b[4] < cfg["small"]:
                tiny += 1
                flag("小目标", f"框 {i} · 面积占比 {b[3]*b[4]:.3%}")
        for (i, a), (j, b) in combinations(enumerate(boxes, 1), 2):
            v = iou(a, b)
            if v >= cfg["overlap"] or v >= 0.999:
                flag(
                    "重复框" if v >= 0.999 and a[0] == b[0] else "高重叠",
                    f"框 {i} / {j} · IoU {v:.3f}",
                )
        for i, p in enumerate(pred, 1):
            if p[5] < cfg["low"]:
                flag("低置信度", f"预测 {i} · {p[5]:.2%}")
        # 模型自己的候选不能当真值。空标签只提示冲突，绝不自动改写。
        if r["human"] and r["run"] and not r["errors"]:
            used, taken = set(), set()
            for i, j, v in pair(pred, boxes, 0.1):
                used.add(i)
                taken.add(j)
                detail = f"预测 {i+1} / 框 {j+1} · IoU {v:.2f}"
                if pred[i][0] != boxes[j][0]:
                    flag("疑似错标", detail)
                if v < cfg["match"]:
                    flag("疑似定位偏差", detail)
            for i, p in enumerate(pred):
                if i not in used and p[5] >= cfg["high"]:
                    flag(
                        "疑似漏标" if boxes else "负样本分歧", f"预测 {i+1} · {p[5]:.2%}，人工判断"
                    )
            for j in set(range(len(boxes))) - taken:
                flag("模型未命中", f"框 {j+1}，核对模型与标签")
        tags = {x[0] for x in issues}
        factors = {
            "低置信度": "低置信度" in tags,
            "人机分歧": bool(
                tags & {"疑似错标", "疑似定位偏差", "疑似漏标", "负样本分歧", "模型未命中"}
            ),
            "高重叠": bool(tags & {"高重叠", "重复框"}),
            "小目标密集": tiny >= cfg["dense"],
            "图像异常": bool(tags & IMAGE_TAGS),
        }
        reasons = {k: weights[k] for k, v in factors.items() if v}
        r.update(
            issues=issues, reasons=reasons, score=sum(reasons.values()), blocked=bool(tags & BLOCK)
        )
        if only_id is not None:
            break
    return rows

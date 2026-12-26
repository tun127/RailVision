"""读取 RSD 发布包。仅写出固定目录和重命名的图像、文本，不执行压缩包中的文件。"""

import csv
import hashlib
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from quality import phash, parse

NAMES = ["spalling", "wheel burn", "squat"]
DIGEST = "64163ac9b276576c9f27656774257bf95c5f4cbfc9c38e264cd031aa3b1c4415"


def prepare(src, expanded=False):
    assert hashlib.sha256(src.read_bytes()).hexdigest() == DIGEST, "请使用 RSD v1.0 原包"
    cv2.setNumThreads(2)
    cv2.setRNGSeed(2027)
    z = zipfile.ZipFile(src)
    rng = random.Random(2027)
    root = Path("expanded" if expanded else "dataset")
    record = Path("experiment/strong" if expanded else "experiment")
    record.mkdir(exist_ok=True, parents=True)
    root.mkdir(exist_ok=False)
    valhash, owners, coords, descriptors = [], [], [], []
    sift = cv2.SIFT_create(nfeatures=180)
    manifest, excluded = [], Counter()
    for split, limit in [("val", 96), ("train", 3216 if expanded else 1152)]:
        paths = sorted(x for x in z.namelist() if f"/images/{split}/" in x and x.endswith(".jpg"))
        rng.shuffle(paths)
        if split == "train":
            # 同时纳入验证图镜像，匹配旋转、镜像等增强版本
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
            matcher.add([np.vstack(descriptors)])
            matcher.train()
        for folder in ["images", "labels"]:
            (root / folder / split).mkdir(parents=True)
        count = 0
        for key in paths:
            txt = z.read(key.replace("/images/", "/labels/")[:-4] + ".txt").decode("utf-8-sig")
            boxes, errors = parse(txt, 3)
            if errors:
                excluded["invalid"] += 1
                continue
            raw = z.read(key)
            gray = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
            h = phash(gray)
            if any((h ^ v).bit_count() <= 8 for v in valhash):
                excluded[split + "_phash"] += 1
                continue
            small = cv2.resize(gray, (288, 288))
            if split == "val":
                for img in [small, cv2.flip(small, 1)]:
                    valhash.append(phash(img))
                    kp, des = sift.detectAndCompute(img, None)
                    owners.extend([len(descriptors)] * len(kp))
                    coords.extend(k.pt for k in kp)
                    descriptors.append(des)
            else:
                kp, des = sift.detectAndCompute(small, None)
                votes = defaultdict(list)
                for a, b in matcher.knnMatch(des, k=2):
                    if a.distance < 0.8 * b.distance:
                        votes[owners[a.trainIdx]].append((kp[a.queryIdx].pt, coords[a.trainIdx]))
                duplicate = False
                for hits in votes.values():
                    if len(hits) < 7:
                        continue
                    pts = np.float32(hits)
                    _, mask = cv2.estimateAffinePartial2D(
                        pts[:, 0].copy(), pts[:, 1].copy(), ransacReprojThreshold=3
                    )
                    if mask is not None and mask.sum() >= 7:
                        duplicate = True
                        break
                if duplicate:
                    excluded["train_sift"] += 1
                    continue
            name = f"{split}_{count:04}"
            (root / "images" / split / (name + ".jpg")).write_bytes(raw)
            (root / "labels" / split / (name + ".txt")).write_text(txt, encoding="utf-8")
            manifest.append((name, key, len(boxes)))
            count += 1
            if count == limit:
                break
        print(split, count, excluded, flush=True)
    (root / "data.yaml").write_text(
        yaml.safe_dump(dict(train="images/train", val=["images/val"], names=NAMES)),
        encoding="utf-8",
    )
    with (record / "split.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("name", "original", "boxes"), *manifest])
    (record / "filter.txt").write_text(str(dict(excluded)), encoding="utf-8")
    if expanded:
        with open("experiment/split.csv", encoding="utf-8") as f:
            original = list(csv.reader(f))[1:]
        # 确认验证集和原 1152 张训练图没有变化
        assert original == [list(map(str, row)) for row in manifest[: len(original)]]


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), "--expanded" in sys.argv)

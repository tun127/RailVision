"""按图像相似度划出未参与训练/调参的测试样本，不以模型预测或类别挑图。"""

from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import sys
import zipfile

import cv2
import numpy as np
import yaml

from prepare import NAMES, DIGEST
from quality import phash, parse


def select(source):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == DIGEST
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2027)
    sift = cv2.SIFT_create(nfeatures=180)
    db = zipfile.ZipFile(source)
    paths = sorted(k for k in db.namelist() if "/images/test/" in k and k.endswith(".jpg"))
    assert len(paths) == 402
    features, loc, owner, codes = [], [], [], []
    removed = {}
    for i, name in enumerate(paths):
        img = cv2.imdecode(np.frombuffer(db.read(name), np.uint8), 0)
        code = phash(img)
        if any((code ^ k).bit_count() <= 8 for k, _ in codes):
            removed[i] = "test_phash"
            continue
        for view in [img, cv2.flip(img, 1)]:
            codes.append((phash(view), i))
            keypoints, desc = sift.detectAndCompute(cv2.resize(view, (288, 288)), None)
            owner.extend([(i, len(features))] * len(keypoints))
            loc.extend(p.pt for p in keypoints)
            features.append(desc)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    matcher.add([np.vstack(features)])
    matcher.train()
    inputs = sorted(Path("expanded/images").glob("*/*.jpg"))
    assert len(inputs) == 2960
    for n, file in enumerate(inputs):
        image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), 0)
        h = phash(image)
        for code, idx in codes:
            if (code ^ h).bit_count() <= 8:
                removed.setdefault(idx, "cross_phash")
        kp, desc = sift.detectAndCompute(cv2.resize(image, (288, 288)), None)
        votes = defaultdict(list)
        for a, b in matcher.knnMatch(desc, k=2):
            if a.distance < 0.8 * b.distance:
                votes[owner[a.trainIdx]].append((kp[a.queryIdx].pt, loc[a.trainIdx]))
        for (idx, _), hits in votes.items():
            if len(hits) < 7 or idx in removed:
                continue
            pts = np.float32(hits)
            _, mask = cv2.estimateAffinePartial2D(
                pts[:, 0].copy(), pts[:, 1].copy(), ransacReprojThreshold=3
            )
            if mask is not None and mask.sum() >= 7:
                removed[idx] = "cross_sift"
        if n % 500 == 0:
            print(n, Counter(removed.values()), flush=True)
    folder = Path("experiment/holdout")
    for sub in ["images/test", "labels/test"]:
        (folder / sub).mkdir(exist_ok=False, parents=True)
    audit = {}
    for i, path in enumerate(paths):
        if i in removed:
            audit[path] = removed[i]
            continue
        txt = db.read(path.replace("/images/", "/labels/")[:-4] + ".txt").decode("utf-8-sig")
        _, errors = parse(txt, 3)
        if errors:
            audit[path] = "invalid"
            continue
        key = f"test_{i:04}"
        audit[path] = key
        (folder / "images/test" / (key + ".jpg")).write_bytes(db.read(path))
        (folder / "labels/test" / (key + ".txt")).write_text(txt, encoding="utf-8")
    (folder / "data.yaml").write_text(
        yaml.safe_dump(dict(names=NAMES, train="images/test", val=["images/test"])),
        encoding="utf-8",
    )
    (folder / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "excluded",
        Counter(removed.values()),
        "test",
        len(list((folder / "images/test").glob("*.jpg"))),
    )


if __name__ == "__main__":
    select(Path(sys.argv[1]))

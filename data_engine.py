"""按来源导入和划分。相似性索引仅保存整数指纹，不缓存图片。"""
import hashlib
import json
import uuid
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from quality import phash

TEMPLATES = {
    "钢轨表面缺陷": ["spalling","wheel burn","squat"],
    "铁路货运": ["车厢","车门关闭","车门开启","车门松动","车门破损","车厢破损",
                "螺栓","锁扣","部件缺失","部件异常","货物异常","货物散落"],
}
# 内置回放由公开验证图重编码。帧的文件摘要已改变，按原视频追溯。
SAMPLE_VIDEO = "a6c088041b4b0ee51270fae9a2d6db19b74405b9feca4cf0a06875ff032a8abc"
FIELDS = {"line":"线路","device":"设备","train":"车次","date":"采集时间","video":"视频来源","parent":"增强原图组"}


def frames(path, interval=1., distance=4, limit=0):
    source = Path(path.strip().strip('"'))
    if not source.is_file() or interval<=0:
        raise ValueError("需要本地视频文件和正数间隔")
    sha = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            sha.update(block)
    cap = cv2.VideoCapture(str(source))
    sequence = uuid.uuid4().hex
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps>0 or not np.isfinite(fps):
            raise ValueError("无法取得帧率，请先转为恒帧率视频")
        i, saved, target, prev = -1,0,0.,None
        while cap.grab():
            i += 1
            if i<round(target):
                continue
            target += max(1,interval*fps)
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError(f"视频第 {i} 帧解码失败")
            h = phash(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            if prev is not None and (prev^h).bit_count()<=distance:
                continue
            prev = h
            yield (f"{source.stem}_{i:09}.png",cv2.imencode(".png",im)[1].tobytes(),None,
                   dict(video=sha.hexdigest(),validation_only=sha.hexdigest()==SAMPLE_VIDEO,filename=source.name,frame=i,seconds=i/fps,sequence=sequence))
            saved += 1
            if limit and saved>=limit:
                break
        if not saved:
            raise ValueError("视频没有可读帧")
    finally:
        cap.release()


def roi_quality(im, rect):
    x,y,r,b = rect
    if not 0<=x<r<=1 or not 0<=y<b<=1:
        raise ValueError("ROI 应为归一化左上、右下坐标")
    h,w = im.shape[:2]
    roi = im[int(h*y):round(h*b),int(w*x):round(w*r)]
    if not roi.size:
        raise ValueError("ROI 小于一像素")
    g = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    return dict(blur=float(cv2.Laplacian(g,cv2.CV_64F).var()),light=float(g.mean()),
                dark=float((g<8).mean()),bright=float((g>247).mean()))


def sift_score(a,b):
    """只对候选对做局部特征检查，返回经几何验证的匹配数。"""
    sift = cv2.SIFT_create(nfeatures=800)
    (k,x),(l,y) = [sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None) for im in (a,b)]
    if x is None or y is None or len(y)<2:
        return 0
    good = [m for m,n in cv2.BFMatcher().knnMatch(x,y,k=2) if m.distance<.72*n.distance]
    if len(good)<4:
        return 0
    _,mask = cv2.findHomography(np.float32([k[m.queryIdx].pt for m in good]),
                                np.float32([l[m.trainIdx].pt for m in good]),cv2.RANSAC,3.)
    return int(mask.sum()) if mask is not None else 0


def partition(rows, fields=(), near=5, frozen=None):
    """共同来源或相似图片形成连通分量。增量版本合并到不同旧分区时强制停止。"""
    from quality import HashIndex
    parent, seen = {}, {}
    index = HashIndex(near)

    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    for r in rows:
        i,f = r["id"],r["info"]
        parent[i]=i
        for key in set(fields)|{"sha","video","parent"}:
            if f.get(key):
                other = seen.setdefault((key,f[key]),i)
                parent[root(i)] = root(other)
        if "ph" in f:
            for _,other in index.matches(f["ph"]):
                parent[root(i)] = root(other)
            index.add(f["ph"],i)
    groups = defaultdict(list)
    for i in parent:
        groups[root(i)].append(i)
    result = {}
    sizes = dict(train=0,val=0,test=0)
    for group in sorted(groups.values(),key=lambda g:(not any(i in (frozen or {}) for i in g),-len(g))):
        fixed = {frozen[i] for i in group if frozen and i in frozen}
        if len(fixed)>1:
            raise ValueError("新增记录连接了旧版本的不同分区，需人工排查泄漏")
        split = next(iter(fixed)) if fixed else min(sizes,key=lambda k:sizes[k]/(8 if k=="train" else 1))
        sizes[split]+=len(group)
        result.update(dict.fromkeys(group,split))
    return result


def version(lib,sid,rows,fields,name,near):
    if not name.strip() or not rows or any(r["state"]!="已确认" or r.get("blocked") or r["info"].get("validation_only") for r in rows):
        raise ValueError("请命名版本并先确认样本")
    frozen, history = {}, {}
    for old, in lib.db.execute("select manifest from versions where sid=?",(sid,)):
        history.update({item["id"]:item for item in json.loads(old)})
        frozen.update({item["id"]:item["split"] for item in json.loads(old)})
    history.update({r["id"]:r for r in rows})
    parts = partition(history.values(),fields,near,frozen)
    manifest = [dict(id=r["id"],rev=r["rev"],source=Path(r["source"]).name,info=r["info"],
                     boxes=r["boxes"],asset=r["asset"],split=parts[r["id"]]) for r in rows]
    with lib.db:
        lib.db.execute("insert into versions(sid,name,manifest) values(?,?,?)",
                       (sid,name,json.dumps(manifest,ensure_ascii=False)))
    return manifest

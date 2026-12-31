"""标注采用原图归一化坐标。不同几何类型共用外接框以兼容旧质检。"""
import math
from itertools import combinations

import cv2
import numpy as np


def envelope(cls, points):
    x,y = zip(*(p[:2] for p in points))
    return [cls,(max(x)+min(x))/2,(max(y)+min(y))/2,max(x)-min(x),max(y)-min(y)]


def crossed(a,b,c,d):
    def turn(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    for i in (0,1):
        if max(a[i],b[i])<min(c[i],d[i]) or max(c[i],d[i])<min(a[i],b[i]):
            return False
    return turn(a,b,c)*turn(a,b,d)<=0 and turn(c,d,a)*turn(c,d,b)<=0


def validate(boxes, shapes):
    if not isinstance(shapes,list) or len(shapes)!=len(boxes):
        raise ValueError("属性数和目标数不一致")
    tracks = set()
    for i,(b,m) in enumerate(zip(boxes,shapes),1):
        if not isinstance(m,dict) or set(m)-{"track","polygon","pose","classify","occluded","truncated","difficult"}:
            raise ValueError(f"目标 {i} 属性非法")
        if any(type(m[k])!=bool for k in ("occluded","truncated","difficult","classify") if k in m):
            raise ValueError(f"目标 {i} 属性必须是开关")
        if "track" in m:
            t = m["track"]
            if type(t)!=int or t<1 or t in tracks:
                raise ValueError(f"目标 {i} 跟踪 ID 冲突或非法")
            tracks.add(t)
        if len({"polygon","pose","classify"} & m.keys())>1:
            raise ValueError(f"目标 {i} 标注类型冲突")
        if m.get("classify") and (len(boxes)!=1 or b[1:5]!=[.5,.5,1,1]):
            raise ValueError("整图分类只能独立使用")
        for key,n in [("polygon",2),("pose",3)]:
            if key not in m:
                continue
            pts = m[key]
            if not isinstance(pts,list) or not pts or any(
                not isinstance(p,list) or len(p)!=n or
                any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in p[:2])
                or (n==3 and (type(p[2])!=int or p[2] not in (0,1,2))) for p in pts):
                raise ValueError(f"目标 {i} 非法轮廓或关键点")
            if n==3:
                continue
            if len(pts)<3 or len(set(map(tuple,pts)))!=len(pts) or not cv2.contourArea(np.float32(pts)):
                raise ValueError(f"目标 {i} 轮廓退化")
            if not np.allclose(envelope(b[0],pts),b[:5],atol=1e-6):
                raise ValueError(f"目标 {i} 外接框与轮廓不一致")
            contour = np.float32(pts)
            # 凸轮廓快捷路径只在顶点顺序与凸包一致时采用。
            hull = cv2.convexHull(contour,returnPoints=False).ravel()
            if len(hull)==len(pts) and len(set(np.diff(np.r_[hull,hull[0]])%len(pts)))==1:
                continue
            for j,k in combinations(range(len(pts)),2):
                if k-j not in (1,len(pts)-1) and crossed(pts[j-1],pts[j],pts[k-1],pts[k]):
                    raise ValueError(f"目标 {i} 多边形自交")


def attributes(r):
    return r["info"].get("shapes",[{} for _ in r["boxes"]])


def interpolate(lib,sid,first,last,track):
    """同源关键帧之间按原帧号插值，仅给没有人工工作的中间帧添加候选。"""
    a,b = [lib.sample(sid,i) for i in (first,last)]
    x,y = a["info"],b["info"]
    if not x.get("sequence") or x.get("sequence")!=y.get("sequence") or not x.get("video") or x["video"]!=y.get("video") or x["frame"]>=y["frame"]:
        raise ValueError("请选择同一视频内顺序正确的首尾帧")
    def key(r):
        for box,m in zip(r["boxes"],attributes(r)):
            if r["human"] and m.get("track")==track and not any(k in m for k in ("pose","polygon","classify")):
                return box
        raise ValueError("两端需先人工保存同一 ID 的矩形框")
    u,v = key(a),key(b)
    if u[0]!=v[0]:
        raise ValueError("同一轨迹类别不一致")
    count = 0
    for item in lib.review_index(sid):
        f = item["info"]
        if f.get("sequence")!=x.get("sequence") or f.get("video")!=x["video"] or not x["frame"]<f["frame"]<y["frame"]:
            continue
        r = lib.sample(sid,item["id"])
        if r["human"] or r["run"] or r["boxes"]:
            continue
        t = (f["frame"]-x["frame"])/(y["frame"]-x["frame"])
        box = [u[0],*[l+(h-l)*t for l,h in zip(u[1:],v[1:])]]
        lib.update(r,[box],shapes=[{"track":track}],interpolated=[first,last])
        count += 1
    return count

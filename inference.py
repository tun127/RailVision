"""复用旧融合和 RailGuard 路径，新增切片还原和逐类阈值。"""
from time import perf_counter

from preannotation import predict
from quality import iou


def run(det, image, conf, nms, size, rules, tile=0):
    limits = [rules.get(n,conf) for n in det.names]
    if not tile:
        boxes,meta = predict(det,image,min(limits),nms,size)
        if not rules:
            return boxes,meta
        indices = [i for i,b in enumerate(boxes) if b[5]>=limits[b[0]]]
        if "shapes" in meta:
            meta["shapes"] = [meta["shapes"][i] for i in indices]
        if "trace" in meta:
            meta["trace"] = [meta["trace"][i] for i in indices]
        meta.update(thresholds=limits)
        return [boxes[i] for i in indices],meta
    if getattr(getattr(det,"model",None),"task",None)!="detect":
        raise ValueError("切片仅用于单模型检测")
    start = perf_counter()
    h,w = image.shape[:2]
    def starts(n):
        end = max(0,n-tile)
        return sorted(set(range(0,end,max(1,int(tile*.75))))|{end})
    candidates,ms,count = [],0,0
    for top in starts(h):
        for left in starts(w):
            patch = image[top:top+tile,left:left+tile]
            ph,pw = patch.shape[:2]
            pred,meta = det.predict(patch,min(limits),nms,size)
            ms += meta["network_ms"]
            count += 1
            for c,x,y,a,b,s in pred:
                if s>=limits[c]:
                    candidates.append([c,(left+x*pw)/w,(top+y*ph)/h,a*pw/w,b*ph/h,s])
    keep = []
    for b in sorted(candidates,key=lambda b:-b[5]):
        if not any(b[0]==p[0] and iou(b,p)>nms for p in keep):
            keep.append(b)
    meta.pop("shapes",None)
    meta.pop("speed",None)
    meta.update(tile=tile,count=count,thresholds=limits,network_ms=ms,ms=(perf_counter()-start)*1000)
    return keep,meta

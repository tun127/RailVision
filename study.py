"""仅使用固定验证集的离线重放。标准验证 AP 与候选截断后的辅助 AP 分开。"""
import json
import time
from pathlib import Path
import numpy as np
import cv2

from detector import Detector, RAIL
from consensus import fuse
from evaluation import metrics
from quality import iou, pair
from store import decode

ROOT = Path("experiment/v14")
METHODS = {"n":[2], "s":[0], "n + TTA":[2,3], "s + TTA":[0,1],
           "s + n":[0,2], "s + n + TTA":[0,1,2,3]}
DUAL = "s + n + TTA"


def save(name, obj):
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf8")


def load(name):
    return json.loads((ROOT/name).read_bytes())


def point(report, threshold, match=.5):
    stats, _, cases = metrics(report,threshold,match)
    zero = sum(not c["pred"] for c in cases)
    return dict(threshold=threshold, **stats, candidates=stats["TP"]+stats["FP"],
                zero=zero, zero_ratio=zero/len(cases))


def sweep(report, match=.5):
    return [point(report,t/100,match) for t in range(1,101)]


def recommend(curve, minimum):
    eligible = [r for r in curve if r["Recall"]>=minimum]
    if not eligible:
        return {}
    return {
        "高召回": max(eligible,key=lambda r:(r["Recall"],-r["FP"])),
        "平衡": max(eligible,key=lambda r:(r["F1"],r["Recall"])),
        "低复核负担": min(eligible,key=lambda r:(r["candidates"],-r["Recall"])),
    }


def ap50(cases, cls):
    # 置信度排序，逐张占用同类 GT。仅在已有 NMS 后候选上评估，不等同框架验证。
    truth = [[b for b in c["gt"] if b[0]==cls] for c in cases]
    positives = sum(map(len,truth))
    if not positives:
        return None
    ordered = sorted([(p[5],i,p) for i,c in enumerate(cases) for p in c["pred"]
                      if p[0]==cls],key=lambda t:-t[0])
    hits = []
    for _,i,p in ordered:
        score,j = max(((iou(p,b),j) for j,b in enumerate(truth[i])),default=(0,-1))
        hits.append(score>=.5)
        if score>=.5:
            truth[i].pop(j)
    tp = np.cumsum(hits)
    pr = tp/np.arange(1,len(tp)+1)
    return float(np.mean([pr[tp/positives>=r].max(initial=0) for r in np.linspace(0,1,101)]))


def row(label, tp, fp, fn):
    return dict(group=label, GT=tp+fn, TP=tp, FP=fp, FN=fn, Precision=tp/max(tp+fp,1),
                Recall=tp/max(tp+fn,1), F1=2*tp/max(2*tp+fn+fp,1))


def breakdown(rep, threshold, match=.5):
    _, cm, cases = metrics(rep,threshold,match)
    classes, groups, errors = [], [], []
    for i,name in enumerate(rep["names"]):
        tp=int(cm[i,i])
        classes.append(dict(row(name,tp,int(cm[:,i].sum())-tp,int(cm[i].sum())-tp),
                            AP50=ap50(rep["cases"],i)))
    sizes=np.zeros((2,3),dtype=int)
    for c in cases:
        ps, gt = c["pred"], c["gt"]
        ids=list(pair(ps,gt,match,True))
        for field, boxes, col, idx in [("FN",gt,2,1),("FP",ps,1,0)]:
            for j,b in enumerate(boxes):
                found=any(t[idx]==j for t in ids)
                big=int(b[3]*b[4]*416**2>=32**2)
                if found:
                    if field=="FN":
                        sizes[big,0]+=1
                    continue
                sizes[big,col]+=1
                errors.append(dict(name=c["name"],kind=field,category=rep["names"][b[0]],box=b))
    for label, counts in zip(["小于 32² px","至少 32² px"],sizes):
        groups.append(row(label,*map(int,counts)))
    for key,title in [("light","亮度"),("blur","清晰度")]:
        if key not in cases[0]:
            continue
        third = np.array_split(sorted(range(len(cases)),key=lambda i:cases[i][key]),3)
        for ids,grade in zip(third,["低","中","高"]):
            if not len(ids):
                continue
            sub = [cases[i] for i in ids]
            fp,fn = sum(c["fp"] for c in sub),sum(c["fn"] for c in sub)
            tp=sum(len(c["gt"]) for c in sub)-fn
            groups.append(row(f'{title}{grade} ({len(ids)} 图)',tp,fp,fn))
    return dict(classes=classes,groups=groups,errors=errors,confusion=cm.tolist())


def infer(models, indices, img):
    views=[]
    for k in indices:
        boxes,_=models[k//2].predict(cv2.flip(img,1) if k%2 else img,conf=.01,iou=.5,size=416)
        if k%2:
            for b in boxes:
                b[1]=1-b[1]
        views.append(boxes)
    return (views[0] if len(views)==1 else fuse(views)),views


def run():
    if (ROOT/"predictions.json").exists() or (ROOT/"ablation.json").exists():
        raise FileExistsError("请在独立副本中另存原实验后再重新测量")
    import torch
    models = [Detector("models/rail_s.pt"),Detector("models/rail_refined.pt")]
    ref = json.loads(Path("experiment/strong/report.json").read_bytes())["cases"]
    assert len(ref)==96
    images=[decode((Path("experiment/val")/c["name"]).read_bytes()) for c in ref]
    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    records={}
    actual={}
    for method,indices in METHODS.items():
        for x in images[:20]:
            infer(models,indices,x)
        times, cases = [],[]
        for x,c in zip(images,ref):
            sync()
            tick=time.perf_counter()
            ps,views=infer(models,indices,x)
            sync()
            times.append((time.perf_counter()-tick)*1000)
            gray=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
            case=dict(name=c["name"],gt=c["gt"],pred=ps,light=float(gray.mean()),
                      blur=float(cv2.Laplacian(gray,cv2.CV_64F).var()))
            if method==DUAL:
                case["views"]=views
            cases.append(case)
        rep=dict(names=RAIL,cases=cases)
        actual[method]=rep
        curve=sweep(rep)
        records[method]=dict(common=point(rep,.30),best=recommend(curve,0)["平衡"],
                             mean=float(np.mean(times)),p95=float(np.percentile(times,95)),
                             timing=times,detail=breakdown(rep,.30))
        print(method,records[method]["common"],records[method]["best"],flush=True)
    save("predictions.json",actual)
    save("ablation.json",dict(methods=records,device=torch.cuda.get_device_name(0)
         if torch.cuda.is_available() else "cpu",warmup=20,size=416,eval_iou=.5,nms=.5,
         source={m.path.name:m.sha for m in models},torch=torch.__version__))


if __name__ == "__main__":
    run()

"""独立设备进程。仅需 OpenCV、NumPy 和 ONNX Runtime，无需安装工作台。"""
import argparse
import hashlib
import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import time

import cv2
import numpy as np


def letterbox(image, size):
    h, w = image.shape[:2]
    k = min(size / w, size / h)
    x, y = max(1, round(w*k)), max(1, round(h*k))
    l, t = (size-x)//2, (size-y)//2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[t:t+y, l:l+x] = cv2.resize(image, (x, y))
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], np.float32)/255, (l,t,x,y)


def decode(raw, pad, thresholds, iou):
    """仅接受 YOLOv8 原始检测头。先去填充，再按实际缩放宽高还原至归一化原图。"""
    if raw.ndim != 3 or raw.shape[:2] != (1, 4+len(thresholds)) or not np.isfinite(raw).all():
        raise ValueError("需要 [1,4+类别数,N] 的有限数值输出")
    points = raw[0].T.astype(np.float32)
    classes = points[:,4:].argmax(1)
    scores = points[:,4:].max(1)
    keep = scores >= np.asarray(thresholds)[classes]
    p, c, s = points[keep,:4], classes[keep], scores[keep]
    l,t,w,h = pad
    a = ((p[:,:2]-p[:,2:]/2-[l,t])/[w,h]).clip(0,1)
    b = ((p[:,:2]+p[:,2:]/2-[l,t])/[w,h]).clip(0,1)
    result = []
    for cls in np.unique(c):
        idx = np.flatnonzero((c==cls) & (b>a).all(1))
        if not len(idx):
            continue
        rects = np.column_stack((a,b-a))[idx].tolist()
        for pos in np.asarray(cv2.dnn.NMSBoxes(rects,s[idx].tolist(),0.,iou)).flatten():
            i = idx[pos]
            result.append([int(cls), *((a[i]+b[i])/2).tolist(), *(b[i]-a[i]).tolist(), float(s[i])])
    return sorted(result,key=lambda b:-b[-1])


class Engine:
    def __init__(self, path, provider="cpu", threshold=None):
        import onnxruntime as ort
        p = Path(path)
        cfg = json.loads(p.with_suffix(".json").read_bytes())
        self.sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if cfg["sha256"] != self.sha or cfg["task"] != "detect":
            raise ValueError("权重摘要或任务类型与清单不符")
        self.names = cfg["names"]
        self.thresholds = [threshold if threshold is not None else cfg["thresholds"].get(n,.3) for n in self.names]
        if not self.names or any(not 0 < v <= 1 for v in self.thresholds):
            raise ValueError("阈值须在 (0,1] 内")
        self.alerts = {self.names.index(n) for n in cfg["alerts"]}
        self.size = cfg["size"]
        self.iou = cfg.get("iou", .5)
        backend = {"cpu":"CPU","cuda":"CUDA","trt":"Tensorrt"}[provider]+"ExecutionProvider"
        if backend not in ort.get_available_providers():
            raise RuntimeError("当前设备不支持 "+backend)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(p),sess_options=options,providers=[backend])
        self.session.disable_fallback()
        if self.session.get_providers()[0] != backend:
            raise RuntimeError("指定后端初始化失败")
        self.input, = self.session.get_inputs()
        if self.input.shape != [1,3,self.size,self.size]:
            raise ValueError("设备端需要固定方形输入，批量为 1")

    def infer(self, image):
        a = time.perf_counter()
        arr, pad = letterbox(image,self.size)
        if self.input.type == "tensor(float16)":
            arr = arr.astype(np.float16)
        b = time.perf_counter()
        raw, = self.session.run(None,{self.input.name:arr})
        c = time.perf_counter()
        boxes = decode(raw,pad,self.thresholds,self.iou)
        d = time.perf_counter()
        return boxes, [(b-a)*1000,(c-b)*1000,(d-c)*1000,(d-a)*1000]


def draw(image, boxes):
    h,w = image.shape[:2]
    for cls,x,y,b,d,s in boxes:
        lt = round((x-b/2)*w),round((y-d/2)*h)
        cv2.rectangle(image,lt,(round((x+b/2)*w),round((y+d/2)*h)),(60,220,255),2)
        cv2.putText(image,f"#{cls} {s:.2f}",lt,cv2.FONT_HERSHEY_SIMPLEX,.6,(60,220,255),2)
    return image


def stream(engine, source, folder, limit=0, cooldown=5, save=False, *, cancel=None, pace=False, session=None):
    """按文件媒体时钟或直播单调时钟抑制同类重复提示，原图与检测结果分开存储。"""
    live = isinstance(source,int) or str(source).startswith(("rtsp://","rtsps://","http://","https://"))
    if limit<0 or cooldown<0 or not np.isfinite(cooldown):
        raise ValueError("帧数和冷却时间须为非负数")
    video = Path(folder).name
    if not live:
        digest = hashlib.sha256()
        with Path(source).open("rb") as handle:
            for block in iter(lambda:handle.read(1048576),b""):
                if cancel is not None and cancel.is_set():
                    return
                digest.update(block)
        video = digest.hexdigest()
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    # 开始采集前先登记所属数据集，异常退出也不会被其他库当成旧版记录。
    if session is not None:
        (folder/"session.json").write_text(json.dumps(session,ensure_ascii=False),encoding="utf8")
    if live and not isinstance(source,int):
        cap = cv2.VideoCapture(source,cv2.CAP_FFMPEG,[
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,8000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,5000])
    else:
        cap = cv2.VideoCapture(source)
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError("无法打开视频源，请检查设备或路径")
        hz = cap.get(cv2.CAP_PROP_FPS)
        if not live and not (np.isfinite(hz) and hz>0):
            raise ValueError("视频缺少有效帧率")
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(total) if not live and np.isfinite(total) and total>0 else 0
        recent, last = deque(maxlen=1000), {}
        start = time.monotonic()
        i = events = 0
        with (folder/"events.jsonl").open("w",encoding="utf8") as log:
            while not limit or i<limit:
                # 文件回放按原视频时间推进，预览限速不计入单帧处理延迟。
                if pace and not live:
                    delay = max(0,start+i/hz-time.monotonic())
                    if cancel is None:
                        time.sleep(delay)
                    else:
                        cancel.wait(delay)
                if cancel is not None and cancel.is_set():
                    break
                tick = time.monotonic()
                ok, image = cap.read()
                if not ok:
                    if live or not i:
                        raise RuntimeError("视频流断开或无法解码")
                    break
                boxes, times = engine.infer(image)
                now = time.monotonic()-start if live else i/hz
                fired = sorted({b[0] for b in boxes} & engine.alerts)
                fired = [c for c in fired if now-last.get(c,-1e10)>=cooldown]
                if fired:
                    file = f"event_{i:08}.jpg"
                    (folder/file).write_bytes(cv2.imencode(".jpg",image)[1].tobytes())
                    item = dict(video=video,frame=i,seconds=now,utc=datetime.now(timezone.utc).isoformat(),
                                classes=[engine.names[c] for c in fired],boxes=boxes,
                                sha256=engine.sha,image=file,status="待人工复核")
                    print(json.dumps(item,ensure_ascii=False),file=log,flush=True)
                    last.update(dict.fromkeys(fired,now))
                    events += 1
                draw(image,boxes)
                if save:
                    if writer is None:
                        writer = cv2.VideoWriter(str(folder/"result.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                                                 hz if 0<hz<=240 else 25,image.shape[1::-1])
                        if not writer.isOpened():
                            raise OSError("无法保存视频")
                    writer.write(image)
                i += 1
                recent.append(times+[(time.monotonic()-tick)*1000])
                stats = dict(frames=i,events=events,targets=len(boxes),total=total,
                             seconds=round(now,3),fps=round(i/max(.000001,time.monotonic()-start),2))
                yield image,boxes,stats
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if "stats" in locals():
            stats["last_n"] = len(recent)
            stats["latency_ms"] = {k:dict(mean=float(np.mean(v)),p95=float(np.percentile(v,95)))
                for k,v in zip(("pre","network","post","inference_total","frame"),zip(*recent))}
            (folder/"metrics.json").write_text(json.dumps(stats,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("source",help="文件路径、摄像头序号或 @env 读取 RV_STREAM")
    parser.add_argument("--out",default="events/"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--provider",choices=["cpu","cuda","trt"],default="cpu")
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--cooldown",type=float,default=5)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    source = os.environ["RV_STREAM"] if args.source=="@env" else args.source
    if args.limit<0 or args.cooldown<0:
        parser.error("帧数和冷却时间不得为负")
    for _,_,stats in stream(Engine(args.model,args.provider),int(source) if source.isdecimal() else source,
                            args.out,args.limit,args.cooldown,args.save):
        if stats["frames"]%30==0:
            print(stats,flush=True)
    print(stats)

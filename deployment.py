"""固定 416 方形输入的导出与实测。预处理和 NMS 对所有后端完全共用。"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
from detector import BASE
from store import decode
from quality import pair


def preprocess(img):
    # 固定验证图均为方图，自备图片用等比例填充，下游需还原到原图坐标。
    h,w = img.shape[:2]
    scale = min(416/w,416/h)
    nw,nh = max(1,round(w*scale)), max(1,round(h*scale))
    arr = np.full((416,416,3),114,np.uint8)
    l,t = (416-nw)//2,(416-nh)//2
    arr[t:t+nh,l:l+nw] = cv2.resize(img,(nw,nh))
    return np.ascontiguousarray(arr[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.


def postprocess(raw):
    from ultralytics.utils.nms import non_max_suppression
    import torch
    # 所有后端均返回 CPU 的 FP32 原始输出，再做同一版 CPU NMS。
    out = non_max_suppression(torch.from_numpy(raw.copy()),.25,.5,nc=3)[0]
    return [[int(k),(x+r)/832,(y+b)/832,(r-x)/416,(b-y)/416,s]
            for x,y,r,b,s,k in out.tolist()]


def describe(values):
    return dict(mean=float(np.mean(values)),p50=float(np.median(values)),
                p95=float(np.percentile(values,95)))


def measure(fn, frames, gpu):
    import torch
    times,outputs=[],[]
    def tick():
        if gpu:
            torch.cuda.synchronize()
        return time.perf_counter()
    with torch.inference_mode():
        for i in range(-20,100):
            img=frames[i%len(frames)]
            a=tick()
            arr=preprocess(img)
            b=tick()
            raw=fn(arr)
            c=tick()
            boxes=postprocess(raw)
            d=tick()
            if i>=0:
                times.append([(b-a)*1000,(c-b)*1000,(d-c)*1000,(d-a)*1000])
                outputs.append(boxes)
    results={k:describe(v) for k,v in zip(["pre","network","post","total"],zip(*times))}
    results["fps"]=1000/results["total"]["mean"]
    results["ms"]=times
    return results,outputs


def compare(ref, actual):
    overlaps,delta=[],[]
    for a,b in zip(ref,actual):
        for i,j,v in pair(a,b,.5,True):
            overlaps.append(v)
            delta.append(abs(a[i][5]-b[j][5]))
    n,m=sum(map(len,ref)),sum(map(len,actual))
    return dict(ref=n,actual=m,matches=len(delta),agreement=2*len(delta)/(n+m) if n+m else None,
                mean_iou=float(np.mean(overlaps)) if overlaps else None,
                score_mae=float(np.mean(delta)) if delta else None,
                score_max=max(delta,default=None))


def benchmark(folder):
    import torch
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect
    torch.set_num_threads(4)
    if hasattr(ort,"preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls()
    folder.mkdir(parents=True,exist_ok=False)
    src=json.loads((BASE/"experiment/strong/report.json").read_bytes())["cases"]
    frames=[decode((BASE/"experiment/val"/c["name"]).read_bytes()) for c in src]
    assert len(frames)==96 and all(x.shape[:2]==(416,416) for x in frames)
    report=dict(input=416,batch=1,warmup=20,iterations=100,torch=torch.__version__,
                onnx=onnx.__version__,ort=ort.__version__,threads=4,conf=.25,nms=.5,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                providers=ort.get_available_providers(),models={})
    for branch in ["rail_refined","rail_s"]:
        pt=BASE/"models"/(branch+".pt")
        path=folder/(branch+".onnx")
        net=YOLO(str(pt)).model.float().eval().fuse(verbose=False)
        for m in net.modules():
            if isinstance(m,Detect):
                m.export=True
                m.format="onnx"
        dummy=torch.zeros(1,3,416,416)
        with torch.no_grad():
            net(dummy)
            torch.onnx.export(net,dummy,str(path),input_names=["images"],output_names=["boxes"],
                              opset_version=17,do_constant_folding=True)
        onnx.checker.check_model(str(path))
        data=dict(pt_bytes=pt.stat().st_size,onnx_bytes=path.stat().st_size,
                  pt_sha=hashlib.sha256(pt.read_bytes()).hexdigest(),
                  onnx_sha=hashlib.sha256(path.read_bytes()).hexdigest(),runs={})
        report["models"][branch]=data
        tasks=["torch_cpu","ort_cpu"]
        if report["gpu"]:
            tasks+=["torch_cuda"]
            if "CUDAExecutionProvider" in report["providers"]:
                tasks.append("ort_cuda")
        for task in tasks:
            gpu=task.endswith("cuda")
            if task.startswith("torch"):
                device="cuda" if gpu else "cpu"
                net=net.to(device)
                def runner(arr):
                    return net(torch.from_numpy(arr).to(device)).cpu().numpy()
            else:
                provider="CUDAExecutionProvider" if gpu else "CPUExecutionProvider"
                options=ort.SessionOptions()
                options.intra_op_num_threads=4
                try:
                    session=ort.InferenceSession(str(path),sess_options=options,providers=[provider])
                    session.disable_fallback()
                    if session.get_providers()[0]!=provider:
                        raise RuntimeError("provider fallback")
                except Exception as e:
                    if not gpu:
                        raise
                    data["cuda_error"]=type(e).__name__
                    continue
                def runner(arr):
                    return session.run(["boxes"],{"images":arr})[0]
            stats,boxes=measure(runner,frames,gpu)
            if task=="torch_cpu":
                reference=boxes
                assert sum(map(len,boxes))>0
            stats["vs_torch_cpu"]=compare(reference,boxes)
            data["runs"][task]=stats
            print(branch,task,stats["total"],stats["vs_torch_cpu"],flush=True)
            if task.startswith("ort"):
                del session
        (folder/"benchmark.json").write_text(json.dumps(report,indent=1))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("folder",type=Path,help="新的实验输出目录")
    benchmark(args.parse_args().folder)

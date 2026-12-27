"""固定 416 输入，输出与 RailVision 相同的归一化检测框。仅处理可信本地模型。"""
import argparse
import json
from pathlib import Path
from detector import RAIL
from deployment import preprocess, postprocess
from store import decode


def detect(model, image, cuda=False):
    import torch  # 在 Windows 先加载 PyTorch 附带的 CUDA 动态库
    import onnxruntime as ort

    provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("指定的执行后端不可用")
    if cuda and hasattr(ort,"preload_dlls"):
        ort.preload_dlls()
    session = ort.InferenceSession(str(model),providers=[provider])
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError("未能启动指定的执行后端")
    h,w = image.shape[:2]
    scale = min(416/w,416/h)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    left,top = (416-nw)//2,(416-nh)//2
    result = session.run(["boxes"],{"images":preprocess(image)})[0]
    boxes = []
    for cls,x,y,bw,bh,score in postprocess(result):
        # 减去补边再还原到输入图像，裁掉跨出边界的部分。
        x1,x2 = [max(0.,min(1.,(v*416-left)/nw)) for v in (x-bw/2,x+bw/2)]
        y1,y2 = [max(0.,min(1.,(v*416-top)/nh)) for v in (y-bh/2,y+bh/2)]
        if x2>x1 and y2>y1:
            boxes.append([cls,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,score])
    return dict(names=RAIL,boxes=boxes,backend=provider)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("model",type=Path)
    args.add_argument("image",type=Path)
    args.add_argument("--cuda",action="store_true")
    opts=args.parse_args()
    print(json.dumps(detect(opts.model,decode(opts.image.read_bytes()),opts.cuda)))

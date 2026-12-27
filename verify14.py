"""对照原模型与发布版续训模型。去除训练机路径，不改变任何张量。"""
from pathlib import Path
import hashlib
import json
import zipfile
import pickletools
import struct

from detector import Detector,BASE
from store import decode
from study import ROOT,save,load,point,sweep,recommend


def release(src,dst):
    with zipfile.ZipFile(src) as z, zipfile.ZipFile(dst,"x") as out:
        for name in z.namelist():
            data=z.read(name)
            if name.endswith("/data.pkl"):
                for op,s,pos in reversed(list(pickletools.genops(data))):
                    if isinstance(s,str) and s.startswith(str(BASE)):
                        assert op.name=="BINUNICODE"
                        buf=Path(s).relative_to(BASE).as_posix().encode()
                        data=data[:pos]+b"X"+struct.pack("<I",len(buf))+buf+data[pos+5+len(s.encode()):]
            out.writestr(name,data)
    with zipfile.ZipFile(src) as a,zipfile.ZipFile(dst) as b:
        assert a.namelist()==b.namelist()
        assert all(a.read(k)==b.read(k) for k in a.namelist() if not k.endswith("/data.pkl"))
    assert str(BASE).encode() not in dst.read_bytes()


if __name__=="__main__":
    from ultralytics.data import utils
    utils.check_font=lambda *a,**k:None
    if (ROOT/"verify512.json").exists():
        raise FileExistsError("请为复现实验保留独立目录")
    dest=BASE/"models/rail_s512.pt"
    src=BASE/"runs/extra14/s512/weights/best.pt"
    release(src,dest)
    checks={}
    ref=load("predictions.json")["s"]["cases"]
    for name in ("rail_s","rail_s512"):
        m=Detector(BASE/f"models/{name}.pt")
        report=dict(names=m.names,cases=[],sha256=m.sha)
        # 与两组续训结果保持相同的 FP32 验证参数。
        for size in ([416,512] if name=="rail_s" else [512]):
            val=m.model.val(data=str(BASE/"runs/extra14/expanded/data.yaml"),imgsz=size,batch=8,
                workers=0,conf=.001,iou=.7,half=False,plots=False,verbose=False,
                project=str(BASE/"runs/extra14"),name=f"verify_{name}_{size}",device=m.device)
            report[str(size)]=dict(map50=float(val.box.map50),map=float(val.box.map),
                                    ap50=val.box.ap50.tolist())
        for c in ref:
            image=decode((BASE/"experiment/val"/c["name"]).read_bytes())
            boxes,_=m.predict(image,.01,.5,512)
            report["cases"].append(dict(name=c["name"],pred=boxes,gt=c["gt"]))
        report["common"]=point(report,.30)
        report["best"]=recommend(sweep(report),0)["平衡"]
        print(name,report["512"],report["common"],report["best"])
        checks[name]=report
    save("verify512.json",checks)

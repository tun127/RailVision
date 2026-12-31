"""只检查环境，不启动训练，不联网。"""
import importlib
from pathlib import Path
import sys

from detector import BASE


def check():
    for directory in ("runtime_deploy",):
        if (BASE/directory).exists():
            sys.path.append(str(BASE/directory))
    errors = []
    print(sys.version)
    for name in ("torch","torchvision","ultralytics","cv2","numpy","scipy","streamlit","onnx","onnxruntime"):
        try:
            m = importlib.import_module(name)
            print(name,m.__version__)
            if name=="torch":
                print(m.cuda.get_device_name(0) if m.cuda.is_available() else "CPU")
            if name=="onnxruntime":
                print(m.get_available_providers())
        except Exception as exc:
            errors.append((name,str(exc)))
    for file in ("models/rail_refined.pt","models/rail_s.pt","editor/geometry.js","editor/index.html"):
        if not (BASE/file).exists():
            errors.append((file,"missing"))
    print(errors or "OK")
    return bool(errors)


if __name__=="__main__":
    raise SystemExit(check())

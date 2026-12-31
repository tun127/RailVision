"""只检查环境，不启动训练，不联网。"""
import importlib
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent


def check_workbench_imports():
    """提前加载工作台首屏依赖，发现混装版本时不打开空白或报错窗口。"""
    try:
        from clues import suggestions
        from preannotation import DIGESTS, FLOOR
        from review_flow import apply_action
        from workbench import monitor
        from monitoring import VideoJob
    except ImportError as exc:
        raise RuntimeError(
            "工作台组件缺失或版本不一致，请使用同一版本的完整源码。"
            f"原始错误：{exc}"
        ) from exc


def check():
    for directory in ("runtime_deploy",):
        if (BASE/directory).exists():
            sys.path.append(str(BASE/directory))
    errors = []
    print(sys.version)
    try:
        check_workbench_imports()
        print("RailVision startup imports OK")
    except Exception as exc:
        errors.append(("RailVision", str(exc)))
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

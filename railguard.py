"""可选的外部检测权重。只支持已核对的 RailGuard 三类 YOLOv8s 版本。"""
import hashlib
import io
import pickletools
import zipfile
from pathlib import Path

FILE = Path("models/railguard_external_416.pt")
ORIGINAL = "4b7a36b03c4421fc5d5670f1f6b6eef5e4933e6add5fb0baeb9985c6d193dd90"
REPACKED = "1217b29fe2941adc971009c57b0f23b84a27152f4e29684a2d433fd6a16b8a3f"
DIGESTS = frozenset((ORIGINAL, REPACKED))


def load_detector(raw, base_path):
    """受限读取外部张量，严格匹配仓库自带模型结构，不运行外部项目代码。"""
    import torch
    from ultralytics import YOLO

    if hashlib.sha256(raw).hexdigest() not in DIGESTS:
        raise ValueError("RailGuard 权重校验失败，请核对来源与版本")
    # Python 类使用不含方法的占位对象，保留模块树、参数和缓冲区。
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name, = [n for n in z.namelist() if n.endswith("/data.pkl")]
        globals_used = {arg for op, arg, _ in pickletools.genops(z.read(name)) if op.name == "GLOBAL"}
    allowed = [set, torch.Size]
    for qualified in globals_used:
        module, name = qualified.split()
        if module.startswith(("torch.nn.modules.", "ultralytics.nn.")):
            allowed.append(type(name, (), {"__module__": module}))
    with torch.serialization.safe_globals(allowed):
        source = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["model"]

    weights = {}

    def collect(node, prefix=""):
        for key in ("_parameters", "_buffers"):
            for name, tensor in vars(node).get(key, {}).items():
                if tensor is not None:
                    weights[prefix + name] = tensor.detach()
        for name, child in vars(node)["_modules"].items():
            if child is not None:
                collect(child, prefix + name + ".")

    collect(source)
    if not base_path.is_file():
        raise FileNotFoundError("请恢复项目自带的 models/rail_s512.pt")
    model = YOLO(str(base_path))
    if model.names != source.names:
        raise ValueError("RailGuard 类别顺序不一致")
    model.model.load_state_dict(weights, strict=True)
    model.model.eval()
    return model

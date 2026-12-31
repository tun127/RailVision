"""设备验证在后台线程读帧。界面只读最新一帧；数据库写入始终在主线程。"""
from contextlib import closing
from datetime import datetime
from pathlib import Path
import json
import threading
import time

from data_engine import SAMPLE_VIDEO
from edge import Engine, stream
from store import decode


class VideoJob:
    def __init__(self, sid, names, model, source, root, limit, cooldown, save, pace):
        self.sid = sid
        self.folder = root/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.limit = limit
        self.stop = threading.Event()
        self.done = threading.Event()
        self.latest = (None,{})
        self.error = ""
        self.last_seen = time.monotonic()
        self.worker = threading.Thread(target=self._work,daemon=True,
            args=(model,names,source,cooldown,save,pace))

    def _work(self,model,names,source,cooldown,save,pace):
        try:
            engine = Engine(model)
            if engine.names!=names:
                raise ValueError("当前数据集与设备包类别不符")
            live = isinstance(source,int) or str(source).startswith(("rtsp://","rtsps://","http://","https://"))
            meta = dict(sid=self.sid,model=model.parent.name,sha256=engine.sha,
                        names=names,source="实时输入" if live else Path(source).name,
                        interrupted=True,paced=pace and not live)
            with closing(stream(engine,source,self.folder,self.limit,cooldown,save,
                                cancel=self.stop,pace=pace,session=meta)) as output:
                for image,_,stats in output:
                    self.latest = (image,stats)
                    # 窗口意外关闭时释放采集设备，避免无限制写入。
                    if time.monotonic()-self.last_seen>60:
                        self.stop.set()
            if self.folder.exists():
                meta.update(stopped=self.stop.is_set(),interrupted=False)
                tmp=self.folder/"session.tmp"
                tmp.write_text(json.dumps(meta,ensure_ascii=False),encoding="utf8")
                tmp.replace(self.folder/"session.json")
        except Exception as exc:
            # 不把可能带凭据的地址和底层调用堆栈写入页面。
            self.error = (str(exc) if isinstance(exc,ValueError) else
                          f"视频任务中断（{type(exc).__name__}），请检查设备包、视频源与磁盘空间")
        finally:
            self.done.set()


def packages(base,names):
    """忽略损坏或未导出完整的设备包，其他包仍可用。"""
    found, rejected = [], []
    for path in sorted(base.glob("*/model.onnx"),reverse=True):
        try:
            manifest=json.loads(path.with_suffix(".json").read_bytes())
            if manifest["task"]=="detect" and manifest["names"]==names:
                if not (isinstance(manifest["alerts"],list) and
                        all(name in names for name in manifest["alerts"]) and
                        isinstance(manifest["thresholds"],dict) and
                        isinstance(manifest["sha256"],str) and len(manifest["sha256"])==64 and
                        type(manifest["size"]) is int and manifest["size"]>0):
                    raise ValueError("设备包清单字段错误")
                found.append((path,manifest))
        except (OSError,ValueError,KeyError,TypeError):
            rejected.append(path.parent.name)
    return found,rejected


def history(root,sid,names):
    if not root.exists():
        return
    for folder in sorted(root.iterdir(),reverse=True):
        if not folder.is_dir():
            continue
        try:
            meta_file=folder/"session.json"
            if meta_file.is_file():
                meta=json.loads(meta_file.read_bytes())
                if meta["sid"]!=sid or meta["names"]!=names:
                    continue
            elif sid==1 and (folder/"metrics.json").is_file():
                # 老版没有保存数据集号，只在初始库展示，不跨库展示历史截图。
                meta={"source":"旧版记录"}
            else:
                continue
            stats=json.loads((folder/"metrics.json").read_bytes())
            if isinstance(stats,dict) and all(isinstance(stats.get(k),int) for k in ("frames","events")):
                yield folder,meta,stats
        except (OSError,ValueError,TypeError,KeyError):
            continue


def read_events(folder):
    try:
        events = []
        with (folder/"events.jsonl").open(encoding="utf8") as f:
            for n,line in enumerate(f,1):
                e = json.loads(line)
                if not isinstance(e,dict) or not all(k in e for k in ("image","frame","utc","boxes","classes","sha256","seconds")):
                    raise ValueError(f"第 {n} 行字段不完整")
                if (type(e["frame"]) is not int or e["frame"]<0 or
                        type(e["seconds"]) not in (float,int) or not 0<=e["seconds"]<float("inf") or
                        not isinstance(e["sha256"],str) or not e["boxes"]):
                    raise ValueError(f"第 {n} 行事件参数不合法")
                if not isinstance(e["boxes"],list) or not all(
                    isinstance(b,list) and len(b)==6 and type(b[0]) is int and b[0]>=0 and
                    all(type(v) in (float,int) and 0<=v<=1 for v in b[1:]) for b in e["boxes"]):
                    raise ValueError(f"第 {n} 行检测框异常")
                if not isinstance(e["classes"],list) or not all(isinstance(v,str) for v in e["classes"]):
                    raise ValueError(f"第 {n} 行类别异常")
                if not isinstance(e["image"],str) or Path(e["image"]).name!=e["image"] or Path(e["image"]).suffix.lower()!=".jpg":
                    raise ValueError(f"第 {n} 行截图文件名不合法")
                events.append(e)
        return events
    except (OSError,TypeError,ValueError) as exc:
        raise ValueError("事件日志损坏或缺失，请检查 "+folder.name) from exc


def imported_project(lib,sid,folder):
    row=lib.db.execute("SELECT project FROM event_imports WHERE sid=? AND recording=?",
                       (sid,folder.name)).fetchone()
    if row:
        return row[0]
    # 迁移旧版产生的项目，核实视频来源与首张记录，避免用户同名项目被误判。
    for p in lib.projects(sid):
        if p["name"]=="设备事件 "+folder.name and p["ids"]:
            r=lib.sample(sid,p["ids"][0])
            if r["run"].get("model")=="ONNX":
                with lib.transaction():
                    lib.db.execute("INSERT OR IGNORE INTO event_imports VALUES(?,?,?)",(sid,folder.name,p["id"]))
                return p["id"]


def import_events(lib,sid,folder,events,models):
    """按采集批次去重。截图、模型结果和项目索引全部成功才提交。"""
    names = lib.sets()[sid][1]
    if not events or not any(m.get("sha256")==events[0]["sha256"] and m.get("names")==names
                             for m in models):
        raise ValueError("原模型清单缺失或类别不符")
    def items():
        for e in events:
            if e["sha256"]!=events[0]["sha256"] or any(b[0]>=len(names) for b in e["boxes"]):
                raise ValueError("同批事件的模型或类别不一致")
            raw=(folder/e["image"]).read_bytes()
            if decode(raw) is None:
                raise ValueError("截图损坏，未导入本批记录")
            yield e["image"],raw,None,dict(video=e.get("video",folder.name),
                recording=folder.name,validation_only=e.get("video")==SAMPLE_VIDEO,
                frame=e["frame"],seconds=e["seconds"])
    with lib.transaction():
        previous=imported_project(lib,sid,folder)
        if previous:
            return previous
        ids=lib.add_ids(sid,items())
        for i,e in zip(ids,events):
            lib.update(lib.sample(sid,i),e["boxes"],run=dict(model="ONNX",sha256=e["sha256"],time=e["utc"]))
        pid=lib.remember_batch(sid,[dict(id=i,sid=sid) for i in ids],"设备事件 "+folder.name)
        lib.db.execute("INSERT INTO event_imports VALUES(?,?,?)",(sid,folder.name,pid))
        return pid

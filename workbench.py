"""工作台的二级操作。只有主动点击按钮才运行视频分析或创建快照。"""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import os

import streamlit as st

from annotations import attributes, interpolate
from data_engine import SAMPLE_VIDEO, FIELDS, frames, version, sift_score
from exchange import FORMATS, archive, read_dataset


def profile(lib,sid,names):
    rules = lib.profile(sid)
    with st.expander("当前数据集 · 标注规范与告警类别"):
        guide = st.text_area("标注规范",value=rules.get("guide",""),key=f"guide{sid}")
        alerts = st.multiselect("设备端需要提示的类别",names,default=rules.get("alerts",[]),key=f"alerts{sid}")
        raw = st.text_input("逐类置信度 JSON",json.dumps(rules.get("limits",{}),ensure_ascii=False),
                            placeholder='{"车门开启": 0.6}',key=f"limits{sid}")
        if st.button("保存业务规则"):
            limits = json.loads(raw)
            if not isinstance(limits,dict) or any(n not in names or type(v) not in (int,float)
                                                or not 0<v<=1 for n,v in limits.items()):
                raise ValueError("请填写类别名和 (0,1] 内的阈值")
            lib.profile(sid,dict(rules,guide=guide,alerts=alerts,limits=limits))
            st.success("规则已保存")


def ingest(lib,sid,names,open_project):
    with st.expander("视频抽帧与多格式导入"):
        kind = st.selectbox("输入类型",["视频",*FORMATS])
        path = st.text_input("本机视频路径或数据目录")
        name = st.text_input("新项目名称")
        fields = {k:st.text_input(label,key="source_"+k) for k,label in FIELDS.items() if k!="video"}
        roi = st.text_input("检测区域（左、上、右、下，0 到 1）","0,0,1,1")
        if kind=="视频":
            col1,col2 = st.columns(2)
            gap = col1.number_input("抽帧间隔（秒）",.001,3600.,.5)
            distance = col2.number_input("相似帧过滤距离（-1 关闭）",-1,64,4)
            limit = st.number_input("最多保留帧数（0 不限）",0,1000000,500)
        else:
            mapping = st.text_input("类别映射 JSON（YOLO 用编号，其他格式用名称）","{}")
        mode = st.radio("处理方式",["直接手标","加入待检测图库"],horizontal=True)
        if st.button("导入并检查",disabled=not path):
            fields["roi_rect"] = list(map(float,roi.split(",")))
            if kind=="视频":
                items = frames(path,gap,distance,limit)
            else:
                mapping = json.loads(mapping)
                if not isinstance(mapping,dict):
                    raise ValueError("映射必须是 JSON 对象")
                items = read_dataset(path,kind,names,mapping)
            def enrich():
                for src,raw,txt,*extra in items:
                    yield src,raw,txt,{**fields,**(extra[0] if extra else {})}
            if mode=="直接手标":
                ids,pid = lib.add_manual(sid,enrich(),name)
                if pid:
                    open_project(pid)
            else:
                ids = lib.add_ids(sid,enrich())
                if ids:
                    lib.remember_batch(sid,[dict(sid=sid,id=i) for i in ids],name)
            st.session_state.msg = f"已导入 {len(ids)} 张，请在图库检查"
            st.rerun()


def dataset_panel(lib,sid,rows,names,examples,near):
    ready = [r for r in rows if not r["blocked"] and r["state"]=="已确认"]
    with st.expander("多格式导出与数据版本"):
        fmt = st.selectbox("目标格式",FORMATS)
        st.caption("按项目范围导出。Detection 和 VOC 只保留外接框。完整属性另存 manifest.json。")
        fields = st.multiselect("附加隔离条件（任一相同即同组）",["line","device","train","date"],format_func=FIELDS.get)
        tag = st.text_input("版本名称")
        validation = examples(ready)
        if validation:
            st.warning("包含内置验证样例。请选择自己的项目后再划分训练集。")
        if st.button("冻结当前确认结果并划分",disabled=validation or not ready):
            v = version(lib,sid,ready,fields,tag,near)
            st.success(f"已冻结 {len(v)} 张")
        versions = {r[0]:f"v{r[0]} · {r[1]} · {r[2]} UTC" for r in lib.db.execute(
            "SELECT id,name,created FROM versions WHERE sid=? ORDER BY id DESC",(sid,))}
        choice = st.selectbox("导出来源",[0,*versions],format_func=lambda i:versions.get(i,"当前已确认记录"))
        if choice:
            ready = json.loads(lib.db.execute("select manifest from versions where id=? and sid=?",(choice,sid)).fetchone()[0])
            counts = Counter(x["split"] for x in ready)
            st.write(dict(counts))
            if len(counts)<3:
                st.warning("独立来源不足三个。请补充独立数据后再训练和测试。")
        if choice and ready and len({r["split"] for r in ready})<3:
            st.caption("只有存在独立 test 数据时才可进行最终测试。")
        if st.button(f"生成交换包 · {len(ready)} 张",disabled=not ready):
            if len(ready)>200:
                file = lib.root/"exports"/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".zip")
                file.parent.mkdir(exist_ok=True)
                archive(lib,ready,names,fmt,output=file)
                st.success(str(file.resolve()))
            else:
                st.download_button("下载交换包",archive(lib,ready,names,fmt),"validation_only.zip" if validation and not choice else "dataset.zip")
    with st.expander("分布与批量修正"):
        counts = Counter(b[0] for r in rows for b in r["boxes"])
        areas = [b[3]*b[4] for r in rows for b in r["boxes"]]
        st.caption(f"目标 {len(areas)} 个 · 面积小于 1% 的目标 {sum(a<.01 for a in areas)} 个")
        confirmed = [r for r in rows if r["state"]=="已确认"]
        if confirmed:
            st.write(f"已确认负样本比例 {sum(not r['boxes'] for r in confirmed)/len(confirmed):.1%}")
        st.dataframe([{"类别":names[i],"数量":counts[i]} for i in sorted(range(len(names)),key=lambda i:counts[i])])
        st.caption("面积占比 · 小于 1% / 1% 到 10% / 其余")
        st.write([sum(a<.01 for a in areas),sum(.01<=a<.1 for a in areas),sum(a>=.1 for a in areas)])
        old = st.selectbox("原类别",names)
        new = st.selectbox("替换为",names)
        matched = [r for r in rows if not r["errors"] and any(names[b[0]]==old for b in r["boxes"])]
        if st.button(f"修改 {len(matched)} 张并退回待复核",disabled=old==new or not matched):
            for r in matched:
                changes = [[names.index(new) if names[b[0]]==old else b[0],*b[1:]] for b in r["boxes"]]
                lib.update(r,changes,shapes=attributes(r))
            st.rerun()


def review_tools(lib,sid,r):
    guide = lib.profile(sid).get("guide")
    if guide:
        st.caption(guide)
    if r["info"].get("video"):
        with st.expander("视频轨迹 · 关键帧插值"):
            st.caption(f"当前图 #{r['id']} · 原帧 {r['info']['frame']}")
            start = st.number_input("起始图片编号",1,value=max(1,r["id"]-2))
            track = st.number_input("跟踪 ID",1)
            if st.button("插值至当前图"):
                n = interpolate(lib,sid,start,r["id"],track)
                st.success(f"新增 {n} 张待复核，已有标注和预测已跳过")
    if r["state"]=="已确认":
        with st.expander("二次复核"):
            if r["info"].get("second_review"):
                st.write(r["info"]["second_review"])
            reviewer = st.text_input("复核人")
            if st.button("复核通过",disabled=not reviewer.strip()):
                info = dict(r["info"],second_review=dict(reviewer=reviewer.strip(),time=datetime.now().isoformat()))
                with lib.db:
                    if not lib.db.execute("update samples set info=?,rev=rev+1 where id=? and rev=?",
                            (json.dumps(info),r["id"],r["rev"])).rowcount:
                        raise ValueError("记录已更新，请刷新")
                    lib.db.execute("insert into history(sample,event,payload) values(?,?,?)",
                                   (r["id"],"二次复核",json.dumps(info["second_review"])))
                st.rerun()


def monitor(lib,sid,names):
    from edge import Engine, stream
    from package_edge import package
    if Path("runtime_deploy").is_dir() and str(Path("runtime_deploy").resolve()) not in sys.path:
        sys.path.append(str(Path("runtime_deploy").resolve()))
    base = Path(os.getenv("RV_TEST_DEVICE","runtime/devices"))
    events_dir = lib.root/"events"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with st.expander("生成设备包"):
        weights = st.selectbox("本地检测权重",sorted(Path("models").glob("*.pt")))
        size = st.select_slider("设备输入边长",[320,416,512,640],value=416)
        cfg = lib.profile(sid)
        alerts = st.multiselect("需复核的类别",names,default=cfg.get("alerts",[]))
        if st.button("导出 ONNX 与独立运行程序",disabled=not weights):
            from detector import Detector
            if Detector(weights).names!=names:
                raise ValueError("当前数据集类别与权重不符")
            path = package(weights,base/stamp,size,alerts,cfg.get("limits"))
            st.success(str(path.parent.resolve()))
    options = list(base.glob("*/model.onnx"))
    if not options:
        st.info("先生成设备包。没有对应权重的业务只能手动标注。")
        return
    model = st.selectbox("设备包",sorted(options,reverse=True))
    sample = Path("runtime/rail20.avi")
    demo = sample.is_file() and st.checkbox("使用钢轨样例回放（20 张实图合成，非现场视频）",value=names==["spalling","wheel burn","squat"])
    source = str(sample) if demo else st.text_input("视频文件路径或摄像头编号",placeholder="本机 MP4 路径，或 0")
    limit = st.number_input("验证帧数上限",1,5000,100)
    cooldown = st.number_input("同类提示冷却秒数",0.,3600.,5.)
    if st.button("开始本机验证",disabled=not source):
        engine = Engine(model)
        if engine.names!=names:
            raise ValueError("当前数据集与设备包类别不符")
        folder = events_dir/stamp
        preview = st.empty()
        for frame,boxes,stats in stream(engine,int(source) if source.isdigit() else source,folder,limit,cooldown,True):
            if stats["frames"]%5==1:
                preview.image(frame,channels="BGR",width=760)
        st.success(str(folder.resolve()))
        st.json(stats)
    imported = {p["name"] for p in lib.projects(sid)}
    for folder in sorted(events_dir.glob("*"),reverse=True)[:5]:
        log = folder/"events.jsonl"
        if not log.exists() or not log.stat().st_size:
            continue
        with st.expander("事件回流 · "+folder.name):
            events = [json.loads(x) for x in log.read_text(encoding="utf8").splitlines()]
            st.caption(f"{len(events)} 条事件 · 需人工判断")
            selected = st.selectbox("查看事件",range(len(events)),key="ev"+folder.name,
                format_func=lambda i:f'帧 {events[i]["frame"]} · {", ".join(events[i]["classes"])}')
            preview_event = events[selected]
            from edge import draw
            from store import decode
            im = decode((folder/Path(preview_event["image"]).name).read_bytes())
            if im is not None:
                st.image(draw(im,preview_event["boxes"]),channels="BGR",width=640)
            if "设备事件 "+folder.name in imported:
                st.caption("本批已导入，请到标注审核打开同名项目。")
                continue
            if st.button("导入告警原图及预测",key=str(folder)):
                meta = next((json.loads(p.with_suffix(".json").read_bytes()) for p in options
                             if json.loads(p.with_suffix(".json").read_bytes())["sha256"]==events[0]["sha256"]),None)
                if not meta or meta["names"]!=names:
                    raise ValueError("原模型清单缺失或类别不符")
                ids = lib.add_ids(sid,((e["image"],(folder/Path(e["image"]).name).read_bytes(),None,
                    dict(video=e.get("video",folder.name),validation_only=e.get("video")==SAMPLE_VIDEO,frame=e["frame"],seconds=e["seconds"])) for e in events))
                rows = [lib.sample(sid,i) for i in ids]
                for r,e in zip(rows,events):
                    lib.update(r,e["boxes"],run=dict(model="ONNX",sha256=e["sha256"],time=e["utc"]))
                lib.remember_batch(sid,rows,"设备事件 "+folder.name)
                st.session_state.msg = "已加入标注审核项目"
                st.rerun()

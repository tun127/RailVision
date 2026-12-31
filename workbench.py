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
            with lib.transaction():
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
                with lib.transaction():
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


def preview_image(image, width, caption=None):
    """小图随页面一起发送，快速切图时旧临时文件可能已经被服务清理。"""
    import base64
    import cv2
    if max(image.shape[:2])<=1600:
        ok,jpeg=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,92])
        if ok:
            src="data:image/jpeg;base64,"+base64.b64encode(jpeg).decode("ascii")
            st.image(src,width=width,caption=caption)
            return
    st.image(image,channels="BGR",width=width,caption=caption)


def stop_if_leaving(page,sid):
    job=st.session_state.get("monitor_job")
    if job and (page!=12 or job.sid!=sid):
        job.stop.set()
        if job.done.is_set():
            st.session_state.pop("monitor_job",None)


@st.fragment(run_every=.3)
def _progress(job):
    import time
    job.last_seen=time.monotonic()
    if job.done.is_set():
        st.rerun()
    frame,stats=job.latest
    left,right=st.columns([4,1])
    if right.button("停止监控",disabled=job.stop.is_set(),type="primary",width="stretch"):
        job.stop.set()
    with left:
        if job.stop.is_set():
            st.info("正在释放视频源并保存已处理的结果…")
        elif stats:
            st.markdown(f"**已处理 {stats['frames']} 帧**　·　{stats['fps']:.1f} FPS　·　当前 {stats['targets']} 个目标　·　{stats['events']} 次告警")
            total=stats["total"]
            if job.limit or total:
                count=min(total,job.limit) if total and job.limit else total or job.limit
                st.progress(min(1.,stats["frames"]/count))
        else:
            st.info("正在加载模型和打开视频…")
    if frame is not None:
        # 短周期刷新时，旧帧的临时 URL 可能在浏览器拉取前过期。仅预览图随页面发送。
        import base64
        import cv2
        if frame.shape[1]>760:
            h=max(1,round(frame.shape[0]*760/frame.shape[1]))
            frame=cv2.resize(frame,(760,h),interpolation=cv2.INTER_AREA)
        ok,jpeg=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,82])
        if ok:
            data=base64.b64encode(jpeg).decode("ascii")
            st.html(f'<img alt="实时检测预览" style="max-width:100%;max-height:60vh" src="data:image/jpeg;base64,{data}">')


def monitor(lib,sid,names,open_project):
    from monitoring import VideoJob, packages, history, read_events, imported_project, import_events
    from package_edge import package
    from edge import draw
    from store import decode
    from detector import RAIL
    if Path("runtime_deploy").is_dir() and str(Path("runtime_deploy").resolve()) not in sys.path:
        sys.path.append(str(Path("runtime_deploy").resolve()))
    base=Path(os.getenv("RV_TEST_DEVICE","runtime/devices"))
    root=lib.root/"events"
    job=st.session_state.get("monitor_job")
    if job:
        if not job.done.is_set():
            if job.sid!=sid:
                job.stop.set()
            _progress(job)
            return
        st.session_state.pop("monitor_job")
        if job.sid==sid:
            if job.error:
                st.error(job.error)
            else:
                count=job.latest[1].get("frames",0)
                status="已停止" if job.stop.is_set() else "检测完成"
                st.success(f"{status} · 已处理 {count} 帧")
    models,bad=packages(base,names)
    if bad:
        st.warning("已跳过无有效清单的设备包 · "+"、".join(bad))
    cfg=lib.profile(sid)
    with st.expander("生成设备包",expanded=not models):
        weights=st.selectbox("本地检测权重",sorted(Path("models").glob("*.pt"),
            key=lambda p:(p.name!="rail_refined.pt",p.name)))
        size=st.select_slider("设备输入边长",[320,416,512,640],value=416)
        alerts=st.multiselect("需复核的类别",names,default=cfg.get("alerts",names if names==RAIL else []))
        if not alerts:
            st.caption("未选择告警类别。只画框，不生成待复核截图。")
        if st.button("导出 ONNX 与独立运行程序",disabled=not weights):
            from detector import Detector
            if Detector(weights).names!=names:
                raise ValueError("当前数据集类别与权重不符")
            stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            path=package(weights,base/stamp,size,alerts,cfg.get("limits"))
            st.session_state.msg=f"已生成设备包 · {path.parent.resolve()}"
            st.rerun()
    if models:
        available=dict(models)
        # 控件在视频运行期间被卸载；从非控件键恢复当前数据集的参数。
        preset=st.session_state.get(f"video_preset_{sid}",{})
        choices=list(available)
        chosen=preset.get("model")
        model=st.selectbox("设备包",choices,format_func=lambda p:p.parent.name,
                           index=choices.index(chosen) if chosen in choices else 0,
                           key=f"device_model_{sid}")
        categories=available[model].get("alerts",[])
        st.caption("告警类别 · "+("、".join(categories) or "未启用，仅显示检测框"))
        sample=Path("runtime/rail20.avi")
        demo=names==RAIL and sample.is_file() and st.checkbox(
            "使用钢轨样例回放（20 张实图合成，非现场视频）",value=preset.get("demo",True),key=f"device_demo_{sid}")
        source=str(sample) if demo else st.text_input("视频文件路径或摄像头编号",
            value=preset.get("source",""),placeholder="本机 MP4 路径，或 0",key=f"device_source_{sid}").strip().strip('"')
        a,b=st.columns(2)
        limit=a.number_input("验证帧数上限",0,10000000,preset.get("limit",100),key=f"device_limit_{sid}",help="0 表示读完整段视频，摄像头需手动停止。")
        cooldown=b.number_input("同类提示冷却秒数",0.,3600.,preset.get("cooldown",5.),key=f"device_cooldown_{sid}")
        pace=a.checkbox("按原速度回放文件",value=preset.get("pace",True),key=f"device_pace_{sid}")
        save=b.checkbox("保存带框视频",value=preset.get("save",False),key=f"device_save_{sid}")
        st.caption("0 帧上限表示持续运行。切换页面会停止本机验证，保留已处理的告警。")
        if st.button("开始本机验证",disabled=not source,type="primary"):
            if source.isdecimal():
                source=int(source)
            elif not Path(source).is_file():
                st.error("找不到本机视频，请检查路径。网络流请使用独立设备程序。")
                return
            st.session_state[f"video_preset_{sid}"]=dict(
                model=model,demo=demo,source=preset.get("source","") if demo else str(source),
                limit=limit,cooldown=cooldown,save=save,pace=pace)
            job=VideoJob(sid,names,model,source,root,limit,cooldown,save,pace)
            st.session_state.monitor_job=job
            job.worker.start()
            st.rerun()
    else:
        st.info("当前数据集没有匹配的设备包。货运任务需要先准备对应检测权重。")

    runs=list(history(root,sid,names))
    if not runs:
        return
    st.divider()
    folder,meta,stats=st.selectbox("检测记录",runs,format_func=lambda x:
        f"{x[0].name[:15]} · {x[1].get('source','视频')} · {x[2]['frames']} 帧 · {x[2]['events']} 次告警")
    latency=stats.get("latency_ms")
    timing=latency.get("frame") if isinstance(latency,dict) else None
    p95=timing.get("p95") if isinstance(timing,dict) else None
    delay=f"{p95:.1f} ms" if type(p95) in (float,int) else "无记录"
    state="未正常结束" if meta.get("interrupted") else "已停止" if meta.get("stopped") else "已结束"
    st.caption(f"{state}　·　{stats.get('fps','—')} FPS　·　整帧 P95 {delay}")
    with st.expander("性能与文件"):
        st.code(str(folder.resolve()))
        if (folder/"result.mp4").is_file():
            st.caption("带框视频已保存为 result.mp4")
        st.json(stats)
    if not stats["events"]:
        st.info("此记录没有触发告警。请核对告警类别、阈值和目标可见性。")
        return
    with st.expander("事件回流 · "+folder.name):
        events=read_events(folder)
        if len(events)!=stats["events"]:
            st.warning("事件条数与检测记录不符，未导入。")
            return
        selected=st.selectbox("查看事件",range(len(events)),key="ev"+folder.name,
            format_func=lambda i:f'帧 {events[i]["frame"]} · {events[i]["seconds"]:.2f} 秒 · {", ".join(events[i]["classes"])}')
        event=events[selected]
        image=folder/event["image"]
        im=decode(image.read_bytes()) if image.is_file() else None
        if im is None:
            st.warning("该截图损坏或缺失，请检查本机文件。")
        else:
            preview_image(draw(im,event["boxes"]),640)
        pid=imported_project(lib,sid,folder)
        if pid:
            if st.button("打开本批标注审核",key="review"+folder.name):
                open_project(pid)
        elif st.button("导入告警原图及预测",key=str(folder),disabled=im is None):
            import_events(lib,sid,folder,events,[m for _,m in models])
            st.session_state.msg="已加入标注审核项目"
            st.rerun()

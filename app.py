import base64
import hashlib
from triage import phase, mandatory, review_label, select_cases
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent
DESKTOP = os.environ.get("RV_DESKTOP") == "1"
st.set_page_config(
    page_title="RailVision · 视觉工作台",
    page_icon=str(BASE / "RailVision.ico") if DESKTOP else None,
    layout="wide", initial_sidebar_state="expanded"
)
loading = None
if DESKTOP and "workspace_started" not in st.session_state:
    loading = st.empty()
    loading.info("正在准备 RailVision 离线工作台，加载本机图库和标注工具…")

import cv2
from detector import RAIL, Detector
from quality import DEFAULT, WEIGHTS, inspect, corners
import workbench as wb
from data_engine import TEMPLATES
from review_flow import apply_action, neighbors
import preannotation as ai
from clues import suggestions
from store import Library, STATES, files, class_names

os.chdir(BASE)
editor = components.declare_component("rail_editor", path=str(BASE / "editor"))
st.markdown(
    """<style>
[data-testid="stHeader"]{background:transparent;height:2.6rem}
.block-container{padding-top:2.25rem;padding-bottom:2rem;max-width:1740px}
[data-testid="stSidebar"]{background:#0e1c2e;border-right:1px solid #22344a}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:1.8rem}
[data-testid="stSidebar"] button{justify-content:flex-start;padding-left:16px;height:42px}
[data-testid="stSidebar"] button[kind=secondary]{border:0;background:transparent;color:#b4c5da}
[data-testid="stSidebar"] button[kind=primary]{background:#123e50;color:#6ff3e5;border-color:#236172}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:0.42rem}
[data-testid="stMetric"]{background:linear-gradient(115deg,#162942,#102034);border:1px solid #223a54;
padding:15px 20px;border-radius:12px}
[data-testid="stMetricLabel"]{color:#9eb5cb}
[data-testid="stMetricValue"]{font-weight:600;color:#eef7ff}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#233950}
h1{font-size:1.7rem;letter-spacing:.03rem;padding:0 0 .35rem}
h3{font-size:1.08rem;padding:.2rem 0}
small,.rv-muted{color:#90a8c1} .rv-k{color:#51ded8;letter-spacing:.16rem;font:bold 11px monospace}
.rv-brand{font:bold 25px Arial;display:flex;gap:11px;align-items:center;margin:0 0 18px}
.rv-brand svg{width:39px;height:39px}.rv-brand span{color:#53e4de}
code{overflow-wrap:anywhere}
</style>""",
    unsafe_allow_html=True,
)
S = st.session_state
pages = {0: "批量检测", 3: "标注审核", 1: "数据管理", 6: "模型评估", 7: "系统设置"}
icons = {0: "center_focus_strong", 3: "edit_square", 1: "folder_open", 6: "monitoring", 7: "tune"}
sections = {
    0: {0:"离线预标注",12:"视频与设备"},
    1: {1: "图库与导出", 4: "数据质检", 11: "未检出图片", 5: "困难样本"},
    6: {6: "效果概览", 9: "误差分析", 10: "模型对比"},
}
for key, value in dict(page=0, focus=None, cfg=DEFAULT.copy(), weights=WEIGHTS.copy()).items():
    S.setdefault(key, value)


def go_to(page, focus=None):
    # 从指定项目的图库或质检记录进入画布，前后切图仍限定在这个项目。
    if page == 3 and S.page in sections[1] and focus is not None and not S.get("queue"):
        scoped = S.get(f"export_scope_{sid}")
        if scoped:
            project = next((p for p in lib.projects(sid) if p["id"] == scoped), None)
            if project and focus in project["ids"]:
                S.queue = dict(sid=sid, ids=project["ids"], label=project_title(project), project=scoped)
    if page == 1 and S.get("queue", {}).get("project"):
        S.export_project = S.queue["project"]
    if page != 3 or focus is None:
        S.pop("queue", None)
    if page == 3 and focus is None:
        S.focus = None
    S.page = page
    if focus is not None:
        S.focus = focus
    st.rerun()


def flash(msg):
    S.msg = msg
    st.rerun()


@st.cache_resource(max_entries=2, show_spinner=False)
def load(path, mtime):
    return Detector(path,multitask=True)


def title(r):
    return f"#{r['id']}  {Path(r['source']).name}"


def draw(img, boxes, names):
    out = img.copy()
    h, w = out.shape[:2]
    k = max(1, round(min(w, h) / 360))
    for b in boxes:
        x, y, u, v = corners(b)
        x, y, u, v = int(x * w), int(y * h), int(u * w), int(v * h)
        color = [(192, 242, 49), (0, 185, 255), (255, 150, 110), (210, 110, 244)][b[0] % 4]
        txt = names[b[0]] if names[b[0]].isascii() else "ID " + str(b[0])
        if len(b) > 5:
            txt += f" {b[5]:.2f}"
        cv2.rectangle(out, (x, y), (u, v), color, k + 1)
        scale = 0.46 * k
        tw, th = cv2.getTextSize(txt, 0, scale, k)[0]
        px = max(0, min(x, w - tw - 8))
        py = max(th + 7, y - 2)
        cv2.rectangle(out, (px, py - th - 7), (px + tw + 7, py), color, -1)
        cv2.putText(out, txt, (px + 3, py - 4), 0, scale, (19, 26, 34), k, cv2.LINE_AA)
    return out


def show(img, caption=None):
    if img is None:
        st.error("图片无法解码")
    else:
        wb.preview_image(img,"stretch",caption)


@st.cache_data(max_entries=48, show_spinner=False)
def thumbnail(path, sha, boxes, names):
    """按图片与工作框缓存预览，避免翻页时反复解码大图。原图只在检测与审核时使用。"""
    from store import decode
    img = decode(Path(path).read_bytes())
    if img is None:
        return ""
    h, w = img.shape[:2]
    factor = min(1., 640 / max(h, w))
    if factor < 1:
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", draw(img, boxes, names), [cv2.IMWRITE_JPEG_QUALITY, 91])
    return base64.b64encode(jpg).decode("ascii") if ok else ""


def cards(items, n=4):
    cols = st.columns(n)
    for i, r in enumerate(items):
        with cols[i % n].container(border=True):
            f = r["info"]
            preview = thumbnail(str((lib.root / r["asset"]).resolve()), f["sha"], r["boxes"], names)
            if preview:
                # 只嵌入自行编码的缩略图，快速切页后不再请求上一页临时媒体地址。
                st.markdown(f'<img alt="标注缩略图" style="display:block;width:100%" '
                            f'src="data:image/jpeg;base64,{preview}">', unsafe_allow_html=True)
            else:
                st.error("图片无法解码")
            st.write(title(r))
            keys = "、".join(sorted({names[b[0]] for b in r["boxes"]}))
            st.caption(
                f'{f["width"]} × {f["height"]}　·　{len(r["boxes"])} 框　·　{r["state"]}　{keys}'
            )
            if st.button("查看标注", key=f"a{r['id']}", width="stretch", disabled=not preview):
                go_to(3, r["id"])


def pick(items, skip_confirmed=False):
    if not items:
        st.info("当前没有符合条件的图片")
        st.stop()
    ids = {r["id"]: r for r in items}
    keys = list(ids)
    idx = keys.index(S.focus) if S.focus in ids else 0
    a, b, c = st.columns([6, 1, 1], vertical_alignment="bottom")
    k = a.selectbox(
        "定位图片",
        keys,
        index=idx,
        format_func=lambda i: title(ids[i]) + "　·　" + ids[i]["state"],
        key=f"pick{sid}_{S.page}_{idx}",
        label_visibility="collapsed" if S.page == 3 else "visible",
    )
    S.focus = k
    pos = keys.index(k)
    before, after = neighbors(items, pos, skip_confirmed)
    if b.button("上一张", disabled=before is None, width="stretch"):
        go_to(S.page, before)
    if c.button("下一张", disabled=after is None, width="stretch"):
        go_to(S.page, after)
    return ids[k]


def statistics():
    # 冷启动时先等待 pandas 完成初始化，避免 Plotly 读取未就绪的 Series。
    import pandas as pd
    import plotly.graph_objects as go

    done = sum(r["state"] == STATES[3] for r in rows)
    values = [
        ("图片总数", len(rows)),
        ("工作标注框", sum(len(r["boxes"]) for r in rows)),
        ("已确认", f"{done} / {len(rows)}"),
        ("有质检提示", sum(bool(r["issues"]) for r in rows)),
    ]
    for col, (label, v) in zip(st.columns(4), values):
        col.metric(label, v)
    left, right = st.columns([1.5, 1])
    with left.container(border=True):
        st.subheader("类别分布 · 工作标注")
        counts = Counter(b[0] for r in rows for b in r["boxes"])
        vals = [counts[i] for i in range(len(names))]
        fig = go.Figure(
            go.Bar(
                y=names,
                x=vals,
                orientation="h",
                text=vals,
                textposition="outside",
                marker_color=["#33d3c8", "#60a5fa", "#eeb761"] * max(1, len(names)),
                width=0.46,
            )
        )
        fig.update_layout(
            height=max(202,32*len(names)+50),
            margin=dict(l=95, r=24, t=6, b=27),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(range=[0, max(vals) * 1.23 + 1], gridcolor="#233549"),
            yaxis=dict(autorange="reversed", type="category"),
            font=dict(color="#bed0e5"),
        )
        st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
    with right.container(border=True):
        st.subheader("复核进度")
        for state in STATES:
            value = sum(r["state"] == state for r in rows)
            st.progress(value / max(1, len(rows)), text=f"{state}　 {value} 张")


def import_images():
    with st.expander("导入图片或 YOLO 目录", expanded=not rows):
        path = st.text_input("本机路径", placeholder=r"D:\datasets\rail 或单张图片路径")
        uploads = st.file_uploader(
            "或上传多张图片和同名 TXT",
            type=["jpg", "jpeg", "png", "bmp", "webp", "txt"],
            accept_multiple_files=True,
        )
        st.caption(
            "优先读取本机路径。支持 images/train ↔ labels/train、train/images ↔ train/labels 及图片旁同名 TXT。重复导入将保留副本。"
        )
        if st.button("导入当前数据集", type="primary"):
            if not path:
                keys = [(Path(u.name).stem.casefold(),u.name.lower().endswith(".txt")) for u in uploads]
                unique = set(keys)
                if len(keys)!=len(unique) or any((k,False) not in unique for k,t in keys if t):
                    raise ValueError("同名图片、重复标签或缺少配对图片，请核对文件名")
            if path:
                ns = class_names(path)
                if ns and ns != names:
                    st.error("目录类别顺序不一致，请在系统设置中新建匹配的数据集")
                    return
                items = files(path)
            else:
                labels = {
                    Path(u.name).stem.casefold(): u.getvalue().decode("utf-8-sig", errors="replace")
                    for u in uploads
                    if u.name.lower().endswith(".txt")
                }
                items = (
                    (u.name, u.getvalue(), labels.get(Path(u.name).stem.casefold()))
                    for u in uploads
                    if not u.name.lower().endswith(".txt")
                )
            n = lib.add(sid, items)
            flash(f"已导入 {n} 张图片" if n else "没有找到支持的图片")


def project_filter(records):
    projects = {p["id"]: p for p in lib.projects(sid)}
    selected = None
    if projects:
        options = [None, *projects]
        key = f"export_scope_{sid}"
        if "export_project" in S:
            target = S.pop("export_project")
            S[key] = target if target in options else None
        selected = st.selectbox("项目范围", options,
                                format_func=lambda k: project_title(projects[k]) if k else "全部图库",
                                key=key)
    scope_ids = set(projects[selected]["ids"]) if selected else None
    return [r for r in records if r["id"] in scope_ids] if scope_ids is not None else records


@st.cache_data(show_spinner=False)
def example_digests():
    return {hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE / "sample/images").iterdir()
            if p.is_file()}


def includes_examples(records):
    digests = example_digests()
    return any(r["info"].get("validation_only") or r["info"]["sha"] in digests for r in records)


def manage():
    with st.expander("图库统计与类别分布"):
        statistics()
    import_images()
    wb.ingest(lib,sid,names,open_project)
    wb.dataset_panel(lib,sid,rows,names,includes_examples,S.cfg["near"])
    a, b, c = st.columns([2, 1, 1])
    q = a.text_input("按文件名搜索")
    status = b.selectbox("审核状态", ["全部"] + STATES)
    cat = c.selectbox("类别", ["全部"] + names)
    view = [
        r
        for r in rows
        if q.lower() in title(r).lower()
        and status in ("全部", r["state"])
        and (cat == "全部" or any(names[x[0]] == cat for x in r["boxes"]))
    ]
    ready = [r for r in view if r["state"] == STATES[3] and not r["blocked"]]
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    page = left.number_input(
        f"共 {len(view)} 张　·　页码（每页 12 张）", 1, max(1, (len(view) + 11) // 12)
    )
    # 内置样例属于验证集，导出不能因为合并了工作区而混入训练集。
    validation = includes_examples(ready)
    if len(ready)>200:
        right.caption("大批次请用版本归档或缩小筛选范围")
    elif ready and not any(m.get("classify") for r in ready for m in r["info"].get("shapes",[])):
        right.download_button(
            f"导出已确认 YOLO · {len(ready)} 张",
            lib.export(ready, names, demo=validation),
            "rail_validation.zip" if validation else "rail_train.zip",
            type="primary",
        )
    else:
        right.caption("确认标注并消除阻断问题后可导出")
    if validation:
        st.caption("所选图片含公开验证样例，整个导出包标为验证用途。训练时请单独选择自己的项目。")
    printable_rows = [r for r in ready if phase(r).startswith("成功")]
    if printable_rows:
        with st.expander("导出 A4 复核单 · 模型候选与人工确认对照"):
            from review_sheet import printable

            chosen = st.selectbox("选择已确认且有预测记录的图片", printable_rows, format_func=title)
            st.download_button(
                "下载复核单",
                printable(chosen, names, lib.image(chosen)),
                f"RailVision_{chosen['id']:06}.html",
                "text/html",
            )
            st.caption("用浏览器打开下载的文件，按 Ctrl+P 选择 A4，关闭浏览器页眉和页脚。")
    cards(view[(page - 1) * 12 : page * 12])


def model_settings():
    with st.expander("模型与参数"):
        dual = ai.DUAL
        choices = ai.choices(names)
        if names!=RAIL:
            choices = [p for p in choices if not p.name.startswith("rail_") and
                       (p.name not in ("yolov8n.pt","yolov8s.pt") or len(names)==80)]
        model = st.selectbox(
            "本地权重", choices, format_func=lambda p: p if isinstance(p, str) else p.name,
            key=f"model_{sid}",
        )
        if names == RAIL and ai.RG not in choices:
            st.caption("RailGuard 未安装或校验未通过，已回退到本地可用模型。")
        if model is None:
            st.info("请在 models 中放入可信 .pt 文件")
            return None
        if model == dual:
            st.caption("YOLOv8s + YOLOv8n，各看原图和镜像。四次前向，分数为同类支持分的平均。")
        elif model == ai.RG:
            st.caption("RailGuard · 外部 YOLOv8s · 钢轨三类　推荐 416 / 0.30")
        elif model.name == "rail_s512.pt":
            st.caption("钢轨三类 · 512 续训对照，建议输入 512")
        elif model.name == "rail_s.pt":
            st.caption("钢轨三类 · YOLOv8s · 2,864 张训练图")
        elif model.name in ("yolov8n.pt", "yolov8s.pt"):
            st.warning("COCO 通用演示，不能识别钢轨缺陷")
        elif model.name == "rail_best.pt":
            st.caption("钢轨三类 · YOLOv8n · 首轮训练")
        elif model.name == "rail_refined.pt":
            st.caption("钢轨三类 · 继续微调 · 评估页可对比两版")
        else:
            st.caption("自备权重，需核对类别及适用范围")
        conf = st.slider(
            "融合分数" if model == dual else "Confidence",
            0.01,
            0.95,
            ai.RG_CONF if model == ai.RG else 0.30 if model == dual else 0.25,
            0.01, key=f"conf_{sid}_{model}",
        )
        if model == dual:
            st.caption("0.30 减少候选框 · 0.20 找回更多目标。分数不是缺陷发生概率。")
        nms = st.slider("NMS IoU", 0.05, 0.95, 0.50, 0.05)
        size = st.select_slider("输入尺寸", [320, 416, 512, 640],
                                value=512 if model != dual and model.name == "rail_s512.pt" else 416,
                                key=f"size_{sid}_{model}")
        tile = st.selectbox("大图切片（仅单检测模型）",[0,512,768,1024],format_func=lambda v:f"{v} px" if v else "关闭")
        cpu = st.checkbox("使用 CPU",disabled=model==dual)
    return model, conf, nms, size, tile, cpu


def run_batch(batch, settings):
    from inference import run
    model, conf, nms, size, tile, cpu = settings
    rules = lib.profile(sid).get("limits",{})
    if model == ai.DUAL:
        from consensus import Consensus
        det = Consensus([load(str(p.resolve()), p.stat().st_mtime_ns) for p in ai.PAIR])
    else:
        det = load(str(model.resolve()), model.stat().st_mtime_ns)
    if cpu and model!=ai.DUAL:
        det = Detector(model,multitask=True)
        det.device = "cpu"
    if tile and (model==ai.DUAL or det.model.task!="detect"):
        raise ValueError("切片只支持单模型检测")
    if det.names != names:
        raise ValueError("模型与当前数据集的类别不一致，请更换模型。")
    if model == ai.RG and det.sha not in ai.DIGESTS:
        raise ValueError("RailGuard 权重校验失败")
    completed = []
    boxes = 0
    progress = st.progress(0, text="正在检测…")
    for i, row in enumerate(batch, 1):
        try:
            image = lib.image(row)
            try:
                pred, meta = run(det,image,conf,nms,size,rules,tile)
            except RuntimeError:
                if model != ai.RG or not det.device.startswith("cuda"):
                    raise
                # 不改变其他会话共享的模型。
                det = Detector(ai.RG)
                det.device = "cpu"
                pred, meta = run(det,image,conf,nms,size,rules,tile)
        except Exception as exc:
            lib.failure(row, exc, ai.DUAL if model == ai.DUAL else model.name)
        else:
            lib.update(row, pred, run=meta)
            completed.append(row)
            boxes += len(pred)
        progress.progress(i / len(batch), text=f"已检测 {i} / {len(batch)} 张 · {boxes} 个框")
    return completed, boxes


def project_title(p):
    return f"#{p['id']}  {p['name']}"


def project_upload(kind):
    upload_key = f"{kind}_{sid}_{S.get('upload_version', 0)}"
    name = st.text_input("项目名", placeholder="可选，留空自动命名", max_chars=60,
                         key=f"name_{upload_key}")
    st.markdown("""<style>
    [data-testid="stFileUploaderDropzoneInstructions"] > div:last-child {display:none}
    [data-testid="stFileUploaderDropzoneInstructions"]::after {content:"拖放图片到这里";font-size:15px}
    [data-testid="stFileUploaderDropzone"] button {font-size:0}
    [data-testid="stFileUploaderDropzone"] button::after {content:"选择图片";font-size:15px}
    [data-testid="stFileUploaderDropzone"]:has(input[webkitdirectory]) button::after {content:"选择文件夹"}
    [data-testid="stFileUploaderDropzone"]:has(input[webkitdirectory]) [data-testid="stFileUploaderDropzoneInstructions"]::after {content:"包含子文件夹中的图片"}
    </style>""", unsafe_allow_html=True)
    source_mode = st.radio("导入方式", ["多选图片", "整个文件夹"], horizontal=True,
                           label_visibility="collapsed", key=f"kind_{upload_key}")
    directory = source_mode == "整个文件夹"
    uploads = st.file_uploader("选择图片文件夹" if directory else "选择多张图片",
                               type=["jpg","jpeg","png","bmp","webp"],
                               accept_multiple_files="directory" if directory else True,
                               key=f"{upload_key}_{directory}", label_visibility="collapsed")
    st.caption("项目和已保存的标注会保留在本机，下次从「标注审核」继续。")
    return name, uploads, directory


def import_uploads(uploads, manual_name=None):
    items = ((u.name, u.getvalue(), None) for u in sorted(uploads, key=lambda u: u.name.casefold()))
    if manual_name is None:
        ids, project = lib.add_ids(sid, items), None
    else:
        ids, project = lib.add_manual(sid, items, manual_name)
    S.upload_version = S.get("upload_version", 0) + 1
    return [lib.sample(sid, k) for k in ids], project


def detect():
    if names!=RAIL:
        st.info("自定义任务 · 货运模板尚未训练。使用匹配的本地权重，或直接开始手动标注。")
        if st.button("进入手动标注"):
            go_to(3)
    st.caption("每次检测创建一个独立项目。模型自动画框后进入审核。想自己画框，请到「标注审核」导入。")
    left, right = st.columns([1.6, 1])
    with left.container(border=True):
        name, uploads, directory = project_upload("ai")
    with right.container(border=True):
        selected = model_settings()
        if not selected:
            st.warning("没有可用的模型，请检查 models 文件夹。")
            return
        model = selected[0]
        label = "RailGuard" if model == ai.RG else ai.DUAL if model == ai.DUAL else model.name
        st.caption(f"{label} · {selected[3]} px · 阈值 {selected[1]:.2f}")
        existing = [r for r in rows if r["state"] == STATES[0] and not r["human"]
                    and r["info"]["width"] and not r["info"].get("manual")]
        prior = {p["id"]:p for p in lib.projects(sid)}
        chosen = None
        if prior and not uploads and not directory:
            chosen = st.selectbox("已有项目重新推理（保留人工标注）",[None,*prior],
                format_func=lambda i:project_title(prior[i]) if i else "仅未标注图库")
            if chosen:
                existing = [lib.sample(sid,i) for i in prior[chosen]["ids"]]
        if uploads or directory:
            source, count = "所选文件夹" if directory else "本次选择", len(uploads)
        else:
            samples_only = existing and all(Path(r["source"]).parent == Path("sample/images") for r in existing)
            source, count = "内置样例" if samples_only else "未标注图片（不含手动项目）", len(existing)
        if chosen:
            source=project_title(prior[chosen])
        st.markdown(f"**{source} · {count} 张**")
        start = st.button(f"开始检测 · {count} 张", disabled=not count, type="primary", width="stretch")
        if not count:
            st.caption("请添加图片。最近的结果可在「标注审核」查看。")
    if start:
        batch = [lib.sample(sid,r["id"]) for r in existing] if not uploads else []
        if uploads:
            batch, _ = import_uploads(uploads)
        readable = [r for r in batch if r["info"]["width"]]
        if not readable:
            st.error("这批图片均无法读取，请在数据管理中检查文件。")
            return
        with st.spinner("正在加载本地模型并检测…"):
            completed, boxes = run_batch(readable, selected)
        if not completed:
            st.error("本批没有检测成功的图片，请检查模型或文件后重试。")
            return
        failed = len(batch) - len(completed)
        S.msg = f"已检测 {len(completed)} 张 · 共 {boxes} 个框"
        if failed:
            S.msg += f" · {failed} 张失败或损坏，详见数据质检"
        project = chosen or lib.remember_batch(sid, completed, name)
        open_project(project)
    if not uploads and not directory and any(Path(r["source"]).parent == Path("sample/images") for r in rows):
        from sample_preview import previews
        st.markdown("**钢轨缺陷示例**　·　RailGuard 历史预测")
        try:
            previews(lib, rows)
        except (OSError, ValueError, KeyError, IndexError):
            st.caption("历史示例不可用，仍可在上方开始检测。")


def demo_reference(r):
    """仅对原图摘要相同的公开样例开放参考层，绝不写入工作标注。"""
    from quality import parse

    name = Path(r["source"]).name
    example = BASE / "sample/images" / name
    label = BASE / "sample/reference" / (Path(name).stem + ".txt")
    if not label.is_file():
        label = BASE / "dataset/labels/val" / (Path(name).stem + ".txt")
    if names != RAIL or not example.is_file() or not label.is_file():
        return []
    if hashlib.sha256(example.read_bytes()).hexdigest() != r["info"]["sha"]:
        return []
    return parse(label.read_text(encoding="utf-8"), len(names))[0]


@st.cache_data(max_entries=6, show_spinner=False)
def canvas_image(path, sha):
    # 普通 JPEG 直接传原始字节。带旋转标记的照片按检测器的原始像素方向解码。
    import io
    from PIL import Image
    from store import decode

    raw = Path(path).read_bytes()
    if raw.startswith(b"\xff\xd8"):
        try:
            with Image.open(io.BytesIO(raw)) as photo:
                if photo.mode == "RGB" and photo.getexif().get(274, 1) == 1:
                    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            pass
    img = decode(raw)
    if img is None:
        raise ValueError("无法读取原图")
    ok, encoded = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("画布预览生成失败")
    return "data:image/png;base64," + base64.b64encode(encoded).decode()


def review_event():
    # 在页面重绘前处理事件。写入成功后只渲染目标图片，画布 iframe 保持不变。
    event = st.session_state.get("review_editor")
    context = st.session_state.get("review_context")
    if not event or not context or event.get("token") == st.session_state.get("last_action"):
        return
    st.session_state.last_action = event["token"]
    ack = dict(token=event["token"], ok=False)
    db = None
    try:
        db = Library(context["root"])
        if event.get("action") == "annotate":
            target, msg = ai.annotate_one(db, context, event, load)
        else:
            target, msg = apply_action(db, context, event)
        st.session_state.focus = target
        ack.update(ok=True, note=msg)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, OverflowError, ImportError) as exc:
        ack["error"] = str(exc)
    finally:
        if db is not None:
            db.db.close()
        st.session_state.review_ack = ack


def review():
    items = [row for row in rows if row["info"]["width"]]
    gallery = items
    queue = S.get("queue")
    available = {r["id"]: r for r in gallery}
    if queue and queue["sid"] != sid:
        S.pop("queue")
        queue = None
        S.focus = None
    if not queue and S.focus not in available:
        project_home(gallery)
        return
    if queue:
        items = [available[i] for i in queue["ids"] if i in available]
        back, all_images = st.columns([1, 3])
        if back.button("← 返回项目", width="stretch"):
            go_to(3)
        if all_images.button("查看全部图片 · 退出批次"):
            S.pop("queue")
            go_to(3, S.focus)
    chosen = pick(items, S.get("review_skip", S.get("skip_done", False)))
    pos = next(i for i, item in enumerate(items) if item["id"] == chosen["id"])
    r = lib.sample(sid, chosen["id"])
    project_id = queue.get("project") if queue else None
    if project_id:
        lib.remember_position(sid, project_id, r["id"])
    manual = bool(r["info"].get("manual"))
    hints = suggestions(r, len(names))
    # 质检只对当前图运行，前面的图片仅用来计算重复提示。
    inspect([x for x in (items if project_id else rows) if x["id"] < r["id"]] + [r], S.cfg, S.weights, only_id=r["id"])
    left, right = st.columns([3.4, 1.1])
    with right.container(border=True):
        count = sum(row["state"] == "已确认" for row in items)
        label = queue["label"] if queue else "全部图片"
        if project_id:
            st.text(label)
            label = "手动标注" if manual else "AI 检测"
        st.markdown(f"**{label}　{pos + 1} / {len(items)}**")
        if queue and len(items) == 1:
            st.caption("这批只有一张。点击上方「查看全部图片」可浏览图库。")
        st.progress(count / len(items), text=f"已确认 {count} 张　·　还剩 {len(items)-count} 张")
        if count == len(items):
            st.success("本批已全部确认" if queue else "图库已全部确认")
            remaining = [x for x in gallery if x["state"] != "已确认"]
            if not project_id and remaining and st.button(f"继续审核图库 · {len(remaining)} 张", width="stretch", type="primary"):
                start_queue(remaining, "其余待审核")
            if st.button("查看并导出已确认图片", width="stretch"):
                go_to(1)
        wb.review_tools(lib,sid,r)
        with st.expander("切图设置"):
            advance = st.toggle("保存或确认后自动下一张", value=S.get("advance", True))
            skip = st.toggle("跳过已确认图片", value=S.get("skip_done", False), key="review_skip")
        S.advance, S.skip_done = advance, skip
        prev, nxt = neighbors(items, pos, skip)
        pending = next((row for row in items if row["state"] != "已确认"), None)
        if not nxt and pending:
            st.caption("后面没有待确认图片。" if skip else "这是最后一张。")
        if pending and pending["id"] != r["id"] and (not nxt or r["state"] == "已确认"):
            if st.button("回到首张未确认图片", width="stretch"):
                go_to(3, pending["id"])
        model_name = r["run"].get("model", "")
        if r["run"].get("sha256") in ai.DIGESTS:
            model_name = "RailGuard · 外部模型"
        if manual and not r["boxes"] and r["state"] != "已确认":
            st.info("拖动画框，或选多边形、关键点逐点标注。Enter 完成绘制，再按一次确认。")
        elif ai.can_annotate(r, names):
            st.info("按 P 自动找框，或点「画框」手动标注。")
        elif r["state"] != "已确认" and r["boxes"]:
            st.caption("拖动框调整位置，拖动边角调整大小。核对后按 Enter 确认。")
        if mandatory(r):
            st.warning("未检出目标，请检查全图后补框或确认无目标")
            if hints:
                st.caption(f'可查看 {len(hints)} 个低分提示，分数范围为 0.20 ≤ 分数 < '
                           f'{r["run"]["conf"]:.2f}。加入草稿后仍需人工确认。')
        if r["run"].get("replay"):
            st.caption("历史预测回放")
        elif r["run"].get("failed"):
            st.warning("检测失败，请返回批量检测重试。")
        if r["errors"] and r["original"] is not None:
            st.warning("源文件有非法行，请对照原文补齐有效框再保存。")
            st.code(r["original"])
        for tag, detail in r["issues"][:6]:
            st.caption(f"• {tag}　{detail}")
        with st.expander("操作与快捷键"):
            if not manual:
                st.markdown("点 **对照** 查看预测或样例参考。未标注图可按 **P** 预标注。")
            st.markdown(
                "**N** 空图勾选无目标  \n"
                "**W** 画框　**V** 选择　**Delete** 删除  \n"
                "**滚轮** 缩放　**空格拖动** 平移  \n"
                "**F** 放大选中框　**0** 全图  \n"
                "按住 **H** 查看无遮挡的原图  \n"
                "**Q / E** 切换框　**1–9** 选择类别  \n"
                "**方向键** 移动 1 像素，按住 Shift 移动 10 像素  \n"
                "**Ctrl+Z / Y** 撤销与重做  \n"
                "**A / D** 前后切图　**Enter** 确认  \n"
                "**Ctrl+S** 保存待复核  \n"
                "拖动边中点可单向缩放。勾选跟随聚焦后，切图或换框会自动放大目标。草稿暂存在本机浏览器，请及时保存。"
            )
        if manual:
            st.caption("草稿暂存在本机浏览器。按 Ctrl+S 可保存待复核。")
        elif st.button("检测下一批", width="stretch"):
            go_to(0)
        with st.expander("标注版本历史" if manual else "预测信息与版本历史"):
            if model_name:
                st.caption(model_name)
            if "ms" in r["run"] and not r["run"].get("replay"):
                st.caption(f'本次检测 {r["run"]["ms"]} ms')
            if r["pred"]:
                import pandas as pd
                st.dataframe(pd.DataFrame([{"类别": names[b[0]], "分数": round(b[5], 3)}
                                           for b in r["pred"]]), hide_index=True, width="stretch")
            if manual:
                st.caption(f'手动标注 · 版本 {r["rev"]}')
            else:
                st.caption(f'{phase(r)} · {review_label(r)} · 版本 {r["rev"]} · 预测 {len(r["pred"])} 个')
            st.text(r["source"])
            st.code(r["original"] if r["original"] is not None else "无源标签")
            if st.checkbox("读取完整历史", key=f'history_{r["id"]}'):
                st.json(lib.history(r), expanded=False)
    with left:
        scope = "local"
        if lib.root.resolve() != (BASE / "runtime/library").resolve():
            scope = hashlib.sha256(str(lib.root.resolve()).encode()).hexdigest()[:20]
        S.review_context = dict(
            sid=sid, id=r["id"], rev=r["rev"], root=str(lib.root.resolve()),
            prev=prev, next=nxt, advance=advance,
        )
        editor(
            img=canvas_image(str(lib.root.resolve() / r["asset"]), r["info"]["sha"]),
            names=names, boxes=r["boxes"], shapes=r["info"].get("shapes",[]), pred_shapes=r["run"].get("shapes",[]), pred=r["pred"], id=r["id"], rev=r["rev"],
            sid=sid, sha=r["info"]["sha"], ack=S.get("review_ack"),
            manual=manual, quick=bool(ai.can_annotate(r, names)), rail=names == RAIL, confirmed=r["state"] == "已确认",
            hints=hints, inQueue=bool(queue and queue["sid"] == sid),
            hasPrev=prev is not None, hasNext=nxt is not None,
            scope=scope, ran=phase(r).startswith("成功"), advance=bool(advance and nxt is not None),
            reference=[] if manual else demo_reference(r), key="review_editor", on_change=review_event,
            default=None,
        )


def check(hard=False):
    tags = sorted({i[0] for r in rows for i in r["issues"]})
    st.caption(
        "启发式排序 · 未检出目标待复核和证据不足的图片优先，其余按分数排序。每类因素最多计一次，缺少模型证据不代表风险低。"
        if hard
        else "导入和保存时自动检查。模型建议仅供参考，明确的空标签按负样本处理。"
    )
    a, b = st.columns([2, 1])
    choice = a.multiselect(
        "包含任一条件" if hard else "问题类型（可多选）", list(WEIGHTS) if hard else tags
    )
    scope = b.selectbox("筛选", ["仅命中", "全部", "仅阻断"] if not hard else ["仅命中", "全部"])
    records = []
    for r in rows:
        hits = r["reasons"] if hard else {x[0] for x in r["issues"]}
        if choice and set(hits).isdisjoint(choice):
            continue
        if (scope == "仅命中" and not hits and not (hard and r["unknown"])) or (scope == "仅阻断" and not r["blocked"]):
            continue
        records.append(r)
    if hard:
        kind = st.radio("困难类型",["全部候选","困难正样本","困难负样本","图像异常"],horizontal=True)
        if kind=="图像异常":
            records = [r for r in records if "图像异常" in r["reasons"]]
        elif kind!="全部候选":
            records = [r for r in records if r["state"]=="已确认" and r["score"]>0 and
                       bool(r["boxes"])==(kind=="困难正样本")]
        a,b,c = st.columns(3)
        k = a.number_input("Top-K",1,max(len(rows),1),min(10,max(len(rows),1)))
        unique = b.checkbox("按感知哈希去重", value=True)
        group = c.selectbox("复核范围",["全部","尚未确认","人工已确认"])
        if group!="全部":
            records = [r for r in records if (r["state"]=="已确认") == (group=="人工已确认")]
        records = select_cases(records,k,S.cfg["near"] if unique else None)
    line = []
    for r in records:
        base = {"图片": title(r), "状态": r["state"]}
        if hard:
            base.update(推理=phase(r),证据="不足" if r["unknown"] else "有候选")
            line.append(
                {
                    **base,
                    "评分": r["score"],
                    "贡献": " / ".join(f"{k} +{v}" for k, v in r["reasons"].items()),
                    "来源": r["source"],
                }
            )
        else:
            for tag, note in r["issues"] or [["通过", ""]]:
                if not choice or tag in choice:
                    line.append({**base, "问题": tag, "说明": note, "来源": r["source"]})
    if not line:
        st.info("当前筛选没有记录")
        return
    import pandas as pd
    table = pd.DataFrame(line)
    a, b = st.columns([2, 1])
    with a:
        st.subheader(f"入选 {len(records)} 张　·　{len(line)} 条记录")
        st.dataframe(table, hide_index=True, width="stretch", height=390)
        # 防止外部文件名或路径在电子表格中被解释为公式
        csv = table.map(
            lambda x: "'" + x if isinstance(x, str) and x.startswith(("=", "+", "-", "@")) else x
        )
        st.download_button(
            "导出筛选结果 CSV", csv.to_csv(index=False).encode("utf-8-sig"), "quality.csv"
        )
        if hard:
            if st.button("按当前排序批量复核"):
                start_queue(records,"困难样本")
            st.download_button(
                "导出困难样本及标签 ZIP",
                lib.export(records, names, True, demo=includes_examples(records)),
                "review_only.zip",
                type="primary",
            )
    with b.container(border=True):
        r = st.selectbox("按编号查看原图", records, format_func=title)
        st.caption(r["source"])
        img = lib.image(r)
        if img is not None:
            overlay = st.checkbox("显示工作框", value=True)
            show(draw(img, r["boxes"], names) if overlay else img)
            if st.button("进入标注审核", type="primary", width="stretch"):
                go_to(3, r["id"])
        else:
            st.error("损坏文件，请核查源路径")
        if img is not None and any(t=="近似重复" for t,_ in r["issues"]):
            import re
            ref = int(re.search(r"#(\d+)", next(note for t,note in r["issues"] if t=="近似重复"))[1])
            if st.button(f"SIFT 局部特征核对 · 对比 #{ref}"):
                st.write("几何一致匹配数",wb.sift_score(img,lib.image(lib.sample(sid,ref))))
        for tag, note in r["issues"]:
            st.caption(f"{tag}　·　{note}")


def settings():
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("新建数据集")
        template = st.selectbox("业务模板",list(TEMPLATES))
        title_new = st.text_input("数据集名称",key="dataset_title")
        if template=="铁路货运":
            st.caption("尚未训练 · 可按具体任务删减类别，先做离线标注。")
        source = st.radio(
            "类别顺序来源", ["手动填写", "读取 YOLO 目录", "读取本地模型"], horizontal=True
        )
        if source == "手动填写":
            ns = [
                x.strip()
                for x in st.text_input("英文逗号分隔，ID 从 0 开始", ",".join(TEMPLATES[template]),key="names_"+template).split(",")
            ]
        elif source == "读取 YOLO 目录":
            path = st.text_input("含 data.yaml 或 classes.txt 的目录")
            ns = class_names(path) if path else []
        else:
            p = st.selectbox(
                "权重", sorted(Path("models").glob("*.pt")), format_func=lambda x: x.name
            )
            ns = load(str(p.resolve()), p.stat().st_mtime_ns).names if p else []
        if ns:
            st.caption("　".join(f"{i} {n}" for i, n in enumerate(ns)))
        if st.button("创建并切换", type="primary", disabled=not ns):
            S.newset = lib.create(title_new, ns)
            S.focus = None
            go_to(1)
        wb.profile(lib,sid,names)
        st.subheader("本机运行")
        st.caption(
            "将可信的 YOLO 检测 .pt 放入 models 后刷新。加载未知来源的权重存在执行恶意代码的风险。"
        )
        st.code(str(BASE))
        st.caption("数据与标注历史保存在 runtime/library。业务规则随数据集保存。")
    with right.container(border=True):
        st.subheader("质检阈值")
        labels = [
            "模糊下限",
            "灰度下限",
            "灰度上限",
            "最短边 px",
            "pHash 距离上限",
            "高重叠 IoU",
            "小目标面积比",
            "密集数量",
            "低置信分界",
            "高置信分界",
            "匹配 IoU",
        ]
        with st.form("thresholds"):
            cfg = {}
            columns = st.columns(2)
            for i, (k, label) in enumerate(zip(DEFAULT, labels)):
                if type(DEFAULT[k]) == float:
                    cfg[k] = columns[i % 2].number_input(
                        label,
                        0.0001,
                        1.0,
                        S.cfg[k],
                        0.0005 if k == "small" else 0.05,
                        format="%.4f",
                    )
                else:
                    cfg[k] = columns[i % 2].number_input(
                        label, 1 if k == "dense" else 0, 100000, S.cfg[k]
                    )
            st.subheader("困难度权重")
            wcols = st.columns(2)
            weights = {
                k: wcols[i % 2].number_input(k, 0, 100, v)
                for i, (k, v) in enumerate(S.weights.items())
            }
            if st.form_submit_button("应用并重算", type="primary"):
                if (
                    not sum(weights.values()) or cfg["low"] >= cfg["high"]
                    or cfg["dark"] >= cfg["bright"]
                    or cfg["bright"] > 255
                    or cfg["near"] > 64
                    or cfg["match"] < 0.1
                ):
                    st.error("至少一项权重大于零，分界需递增，灰度不超过 255，哈希距离不超过 64，匹配 IoU ≥ 0.1")
                else:
                    S.cfg, S.weights = cfg, weights
                    lib.profile(sid,dict(lib.profile(sid),quality=cfg,weights=weights))
                    flash("规则已应用")


def evaluation():
    from evaluation import panel

    panel(show, draw)


def compare_models():
    from insights import experiments, fusion_panel
    with st.expander("双模型如何选框", expanded=S.pop("show_comparison", False)):
        st.caption("两个模型分别看原图和镜像，共四次预测。选择一个框，可以查看它得到了哪些预测的支持。")
        if names == RAIL:
            examples = [r for r in rows if Path(r["source"]).parent == Path("sample/images")
                        and not r["run"] and not r["rev"]]
            if examples and st.button(f"回放验证记录 · {len(examples)} 张"):
                from replay import replay_plan
                plan = replay_plan(examples, lib.root)
                for row, pred, meta in plan:
                    lib.update(row, pred, run=meta)
                S.show_comparison = True
                flash(f"已回放 {len(plan)} 张公开样例，未运行模型。")
        fusion_panel(rows, lib, names, draw, show, S, go_to)
    experiments()


def start_queue(records, label):
    ids = [r["id"] for r in records if r["info"]["width"]]
    if not ids:
        st.warning("没有可读图片")
        return
    S.queue = dict(sid=sid, ids=ids, label=label)
    S.review_skip = False
    S.skip_done = False
    go_to(3, ids[0])


def open_project(project_id):
    project = next((p for p in lib.projects(sid) if p["id"] == project_id), None)
    if not project:
        raise ValueError("没有找到此项目，请重新选择。")
    index = {r["id"]: r for r in lib.review_index(sid) if r["info"]["width"]}
    ids = [k for k in project["ids"] if k in index]
    if not ids:
        raise ValueError("项目内没有可读图片。")
    S.queue = dict(sid=sid, ids=ids, label=project_title(project), project=project_id)
    S.review_skip = S.skip_done = False
    current = project["current_image"]
    if current not in ids:
        current = next((k for k in ids if index[k]["state"] != "已确认"), ids[0])
    go_to(3, current)


def project_home(gallery):
    left, right = st.columns([1, 1.12])
    with left.container(border=True):
        st.subheader("新建手动标注项目")
        st.caption("从空白画布开始，自己画框。此项目不会运行 AI。")
        name, uploads, _ = project_upload("manual")
        if st.button(f"开始手动标注 · {len(uploads)} 张", type="primary", disabled=not uploads, width="stretch"):
            records, project = import_uploads(uploads, manual_name=name)
            if project:
                broken = sum(not r["info"]["width"] for r in records)
                if broken:
                    S.msg = f"已跳过 {broken} 张损坏图片，详见数据质检"
                open_project(project)
            else:
                st.error("没有可读的图片，请重新选择。")
    with right.container(border=True):
        st.subheader("我的项目")
        projects = lib.projects(sid)
        index = {r["id"]: r for r in gallery}
        if not projects:
            st.caption("还没有项目。可以在左侧导入图片自己画框，也可以先去批量检测，让 AI 预标注。")
            if st.button("去批量检测", width="stretch"):
                go_to(0)
        if len(projects) > 5:
            query = st.text_input("搜索项目名")
            projects = [p for p in projects if query.casefold() in p["name"].casefold()]
        for p in projects:
            ids = [k for k in p["ids"] if k in index]
            if not ids:
                continue
            n = sum(index[k]["state"] == "已确认" for k in ids)
            kind = "手动标注" if p["kind"] == "manual" else "AI 检测"
            pos = ids.index(p["current_image"]) + 1 if p["current_image"] in ids else 1
            if st.button(project_title(p), key=f"open_project_{p['id']}", width="stretch"):
                open_project(p["id"])
            st.caption(f"{kind}　·　已确认 {n}/{len(ids)} 张　·　上次在第 {pos} 张")
        if projects:
            with st.expander("修改项目名"):
                p = st.selectbox("选择项目", projects, format_func=project_title)
                new_name = st.text_input("新项目名", p["name"], max_chars=60, key=f"rename_{p['id']}")
                if st.button("保存项目名", disabled=not new_name.strip()):
                    lib.rename_project(sid, p["id"], new_name)
                    flash("已保存项目名")
        if gallery and st.button("浏览全部图库", width="stretch"):
            go_to(3, gallery[0]["id"])


def zero_page():
    import pandas as pd

    empty = [r for r in rows if phase(r) == "成功无框"]
    queue = [r for r in empty if mandatory(r)]
    st.caption("这里只列出模型成功运行但没有画框的图片。请检查是否漏检，确实没有缺陷再确认无目标。")
    st.markdown(f"**未检出 {len(empty)} 张　·　待检查 {len(queue)} 张　·　已确认 {len(empty)-len(queue)} 张**")
    if queue and st.button(f"开始复核无框图片 · {len(queue)} 张",type="primary"):
        start_queue(queue, "未检出图片")
    status = st.radio("状态",["待检查","已确认","全部"], horizontal=True)
    shown = [r for r in empty if status == "全部" or (status == "待检查") == mandatory(r)]
    if not shown:
        st.info("当前筛选没有记录")
        return
    a,b = st.columns([2,1])
    a.dataframe(pd.DataFrame([dict(图片=title(r),推理=("回放 · " if r["run"].get("replay") else "")+phase(r),审核=review_label(r),
            状态=r["state"],工作框=len(r["boxes"]),补标=r["added"]) for r in shown]),
            height=420,hide_index=True,width="stretch")
    with b:
        r=st.selectbox("选择图片",shown,format_func=title)
        show(lib.image(r))
        if mandatory(r):
            count = len(suggestions(r, len(names)))
            st.caption(f"复核时可选看 {count} 个低分提示" if count else "没有额外提示，请核查全图")
        if r["info"]["width"] and st.button("进入标注审核"):
            go_to(3,r["id"])


S.workspace_started = True
lib = Library(Path(os.environ.get("RV_HOME", "runtime/library")))
if DESKTOP:
    st.markdown("""<style>
    [data-testid="stSidebar"] button{height:36px}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.28rem}
    [data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.62rem}
    .block-container{padding:2rem 3.1rem 1rem}
    [data-testid="stHeader"]{display:none}
    [data-testid="stMetric"]{padding:10px 16px}
    [data-testid="stCaptionContainer"] p{font-size:15px}
    h1{font-size:2rem!important}
    </style>""",unsafe_allow_html=True)
if not lib.sets():
    demo = lib.create("钢轨表面缺陷 · RSD", RAIL)
    lib.add(demo, files("sample"))
sets = lib.sets()
if loading is not None:
    loading.empty()
if "dataset" not in S:
    last = lib.db.execute("SELECT value FROM preference WHERE key='dataset'").fetchone()
    if last and int(last[0]) in sets:
        S.dataset = int(last[0])
if "newset" in S:
    S.dataset = S.pop("newset")
with st.sidebar:
    st.markdown(
        """<div class="rv-brand"><svg viewBox="0 0 40 40">
    <rect width="40" height="40" rx="11" fill="#16475a"/><path d="M16 8L8 32M24 8L32 32M13 16H27M10 24H30" fill="none" stroke="#5ce9e0" stroke-width="3.2"/></svg>
    <div>Rail<span>Vision</span></div></div>""",
        unsafe_allow_html=True,
    )
    if len(sets) > 1:
        sid = st.selectbox("当前数据集", list(sets), format_func=lambda x: sets[x][0], key="dataset")
    else:
        sid = next(iter(sets))
    names = sets[sid][1]
    if S.get("active_set")!=sid:
        S.active_set = sid
        S.focus = None
        S.pop("queue",None)
        rules = lib.profile(sid)
        S.cfg = {**DEFAULT,**rules.get("quality",{})}
        S.weights = {**WEIGHTS,**rules.get("weights",{})}
        with lib.db:
            lib.db.execute("INSERT OR REPLACE INTO preference VALUES('dataset',?)",(str(sid),))
    st.divider()
    order = [0, 3, 1, 6, 7]
    main = next((key for key, tabs in sections.items() if S.page in tabs), S.page)
    for i in order:
        if i == 7:
            st.divider()
        name = pages[i]
        if st.button(
            name,
            icon=f":material/{icons[i]}:",
            type="primary" if main == i else "secondary",
            width="stretch",
        ):
            go_to(i)
    st.caption(f"2.0 · 离线运行　·　{len(names)} 个类别")
try:
    wb.stop_if_leaving(S.page,sid)
    if S.page==0:
        rows = [dict(r) for r in lib.db.execute("SELECT id,source,asset,state,human,info FROM samples WHERE sid=? ORDER BY id",(sid,))]
        for row in rows:
            row["info"]=json.loads(row["info"])
    else:
        rows = lib.review_index(sid) if S.page == 3 else lib.rows(sid) if main in (1,6) else []
    if S.page == 3:
        st.markdown(
            '<style>.block-container{padding:2.45rem 2.5rem 0.6rem}'
            '.rv-review{padding-bottom:6px}'
            '[data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:0.54rem}'
            '.rv-review{display:flex;align-items:center;gap:15px;font-size:21px;font-weight:650}'
            '</style><div class="rv-review">标注审核 <span class="rv-k">REVIEW　/　02</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="rv-k">RAILVISION　 /　 {order.index(main)+1:02d}</div>', unsafe_allow_html=True)
        st.title(pages[main])
        if main in sections:
            tabs = sections[main]
            for col, (dest, label) in zip(st.columns(len(tabs)), tabs.items()):
                if col.button(label, key=f"sub_{dest}", width="stretch",
                              type="primary" if dest == S.page else "secondary"):
                    go_to(dest)
    if main == 1:
        rows = project_filter(rows)
        if S.page != 11:
            inspect(rows, S.cfg, S.weights)
    if "msg" in S:
        message = S.pop("msg")
        if S.page == 3:
            st.toast(message)
        elif "失败" in message and "失败 0 张" not in message:
            st.warning(message)
        else:
            st.success(message)
    if main==6 and names!=RAIL:
        st.info("当前业务未绑定评估结果。钢轨历史实验请切换至钢轨数据集查看。")
        st.stop()
    if S.page == 9:
        from insights import sensitivity
    {0: detect, 12:lambda:wb.monitor(lib,sid,names,open_project), 1: manage, 3: review, 4: check, 5: lambda: check(True), 6: evaluation,
     7: settings, 9: lambda: sensitivity(draw, show), 10: compare_models, 11: zero_page}[S.page]()
except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, ImportError, cv2.error) as e:
    st.error(f"操作未完成，请检查输入与文件权限。{e}")
finally:
    lib.db.close()

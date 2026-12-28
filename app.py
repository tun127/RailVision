import base64
import hashlib
import uuid
from triage import phase, mandatory, totals, review_label, select_cases
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from detector import BASE, RAIL, Detector
from quality import DEFAULT, WEIGHTS, inspect, corners
from review_flow import apply_action, neighbors
import preannotation as ai
from clues import suggestions
from store import Library, STATES, files, class_names

st.set_page_config(
    page_title="RailVision · 视觉质检", layout="wide", initial_sidebar_state="expanded"
)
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
pages = [
    "数据总览",
    "数据集管理",
    "智能检测",
    "标注审核",
    "数据质检",
    "困难样本",
    "模型评估",
    "系统设置",
    "融合溯源",
    "阈值与误差",
    "消融与部署",
    "零预测复核",
]
icons = [
    "dashboard",
    "folder_open",
    "center_focus_strong",
    "edit_square",
    "fact_check",
    "filter_alt",
    "monitoring",
    "tune",
    "layers",
    "query_stats",
    "speed",
    "assignment_late",
]
for key, value in dict(page=0, focus=None, cfg=DEFAULT.copy(), weights=WEIGHTS.copy()).items():
    S.setdefault(key, value)


def go_to(page, focus=None):
    if page != 3:
        S.pop("queue", None)
    S.page = page
    if focus is not None:
        S.focus = focus
    st.rerun()


def flash(msg):
    S.msg = msg
    st.rerun()


@st.cache_resource(max_entries=2, show_spinner=False)
def load(path, mtime):
    return Detector(path)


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
        st.image(img, channels="BGR", caption=caption, width="stretch")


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
            a, b = st.columns(2)
            if a.button("检测", key=f"d{r['id']}", width="stretch"):
                go_to(2, r["id"])
            if b.button("审核", key=f"a{r['id']}", width="stretch"):
                go_to(3, r["id"])


def pick(items, skip_confirmed=False):
    if not items:
        st.info("当前没有符合条件的图片")
        st.stop()
    ids = {r["id"]: r for r in items}
    keys = list(ids)
    # 首次演示从有额外候选框的真实案例开始，保留其它图片的顺序。
    initial = (
        1 if len(items) > 1 and items[1]["source"] == str(Path("sample/images/val_0001.jpg")) else 0
    )
    # 直接进审核从第一张开始；从检测或质检进入则保留选中的图。
    idx = keys.index(S.focus) if S.focus in ids else (0 if S.page == 3 else initial)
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


def summary():
    done = sum(r["state"] == STATES[3] for r in rows)
    values = [
        ("图片总数", len(rows)),
        ("工作标注框", sum(len(r["boxes"]) for r in rows)),
        ("已确认", f"{done} / {len(rows)}"),
        ("有质检提示", sum(bool(r["issues"]) for r in rows)),
    ]
    for col, (label, v) in zip(st.columns(4), values):
        col.metric(label, v)
    if demo_mode:
        fresh = sum(not r["rev"] and not r["run"] and r["state"] != "已确认" for r in rows)
        action, note = st.columns([1, 3], vertical_alignment="center")
        if action.button(f"回放验证记录 · {fresh} 张" if fresh else "没有待回放样例",
                         disabled=not fresh, width="stretch"):
            from replay import replay_plan
            plan = replay_plan(rows, lib.root)
            for row, pred, meta in plan:
                lib.update(row, pred, run=meta)
            flash(f"已回放 {len(plan)} 张历史预测。可前往融合溯源或零预测复核。")
        note.caption("从本地读取四视图预测，融合阈值 0.30。保留已操作的图片和导入标签，回放不运行模型。")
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
            height=202,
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
    counts = totals(rows)
    ratio = "暂无成功推理" if counts["ratio"] is None else f'{counts["ratio"]:.1%}'
    st.info(f'无候选 {counts["zero"]} / {counts["success"]}（{ratio}）　·　强制复核 {counts["pending"]} 张　·　'
            f'推理失败 {counts["failed"]} 张　·　已确认负样本 {counts["negatives"]} 张　·　已确认补标 {counts["added"]} 框')
    st.subheader("样本预览")
    cards(sorted(rows, key=lambda r: -len(r["boxes"]))[:4])


def manage():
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
        if st.button("导入当前数据集", type="primary", disabled=demo_mode):
            if path:
                ns = class_names(path)
                if ns and ns != names:
                    st.error("目录类别顺序不一致，请在系统设置中新建匹配的数据集")
                    return
                items = files(path)
            else:
                labels = {
                    Path(u.name).stem: u.getvalue().decode("utf-8-sig", errors="replace")
                    for u in uploads
                    if u.name.lower().endswith(".txt")
                }
                items = (
                    (u.name, u.getvalue(), labels.get(Path(u.name).stem))
                    for u in uploads
                    if not u.name.lower().endswith(".txt")
                )
            n = lib.add(sid, items)
            flash(f"已导入 {n} 张图片" if n else "没有找到支持的图片")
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
    if ready:
        right.download_button(
            f"导出已确认 YOLO · {len(ready)} 张",
            lib.export(ready, names, demo=demo_mode),
            "rail_demo_val.zip" if demo_mode else "rail_train.zip",
            type="primary",
        )
    else:
        right.caption("确认标注并消除阻断问题后可导出")
    if demo_mode and ready:
        st.caption("演示图片来自固定验证集。导出包保留 YOLO 标签并标为验证用途，请勿用于训练。")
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


def detect():
    r = pick([x for x in rows if x["info"]["width"]])
    left, right = st.columns([2.75, 1])
    with right.container(border=True):
        st.subheader("推理参数")
        pair_paths, dual = ai.PAIR, ai.DUAL
        choices = ai.choices(names, demo_mode)
        model = st.selectbox(
            "本地权重", choices, format_func=lambda p: p if isinstance(p, str) else p.name,
            key=f"model_{sid}_{demo_mode}",
        )
        if names == RAIL and ai.RG not in choices:
            st.caption("RailGuard 未安装或校验未通过，已回退到本地可用模型。")
        if model is None:
            st.info("请在 models 中放入可信 .pt 文件")
            return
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
        if demo_mode:
            nms, size = .5, 416
            st.caption("固定输入 416 × 416　·　NMS IoU 0.50")
        else:
            nms = st.slider("NMS IoU", 0.05, 0.95, 0.50, 0.05)
            size = st.select_slider("输入尺寸", [320, 416, 512, 640], value=512 if model != dual and model.name == "rail_s512.pt" else 416, key=f"size_{sid}_{model}")
        scope = st.selectbox("处理范围", ["当前图片", "所有未标注", "全部可读图片"])
        st.caption("调整后点击推理。已有人工作业或导入标签时，只更新预测。")
        run_only = st.button("运行推理", type="primary", width="stretch")
        review_after = st.button("推理并审核本批", width="stretch", help="完成后只显示本次推理成功的图片")
        if run_only or review_after:
            batch = (
                [r] if scope == "当前图片" else [
                    x for x in rows if x["info"]["width"]
                    and (scope == "全部可读图片" or x["state"] == STATES[0])
                ]
            )
            if not batch:
                st.info("没有符合条件的图片，请调整处理范围。")
                return
            try:
                if model == dual:
                    from consensus import Consensus
                    det = Consensus([load(str(p.resolve()), p.stat().st_mtime_ns) for p in pair_paths])
                else:
                    det = load(str(model.resolve()), model.stat().st_mtime_ns)
            except Exception as exc:
                for x in batch:
                    lib.failure(x, exc, "双模型复核" if model == dual else model.name)
                st.error(f"模型加载失败，已记录 {len(batch)} 张失败状态，请检查本地权重。")
                return
            if det.names != names:
                st.error("类别字典不符。请在设置中按此模型新建数据集。")
            else:
                bar = st.progress(0)
                failures = 0
                completed = []
                for i, x in enumerate(batch):
                    try:
                        pred, meta = ai.predict(det, lib.image(x), conf, nms, size)
                    except Exception as exc:
                        lib.failure(x, exc, "双模型复核" if model == dual else model.name)
                        failures += 1
                    else:
                        lib.update(x, pred, run=meta)
                        completed.append(x)
                    bar.progress((i + 1) / len(batch))
                msg = f"真实推理完成，共 {len(completed)} 张。失败 {failures} 张，已记录本次状态"
                if review_after and completed:
                    S.msg = f"已进入审核 · {len(completed)} 张" + (f"　推理失败 {failures} 张" if failures else "")
                    start_queue(completed, "本次预标注")
                flash(msg)
        if st.button("进入标注审核", width="stretch"):
            go_to(3, r["id"])
    with left:
        run = r["run"]
        if run.get("failed"):
            st.error("本次推理失败 · " + run["error"] + "，请核查模型后重试")
        elif run.get("replay"):
            st.info(f'历史预测回放 · 双模型 416 px　融合阈值 0.30　共 {len(r["pred"])} 个候选。'
                    '本次未运行模型，点击右侧运行推理可实测。')
        elif run:
            for col, (k, v) in zip(
                st.columns(3),
                [
                    ("目标数量", len(r["pred"])),
                    ("网络耗时", f'{run["network_ms"]} ms'),
                    ("调用总耗时", f'{run["ms"]} ms'),
                ],
            ):
                col.metric(k, v)
            st.caption(
                f'最近一次结果 · {run["model"]}　{run["device"]}　Conf {run["conf"]}　IoU {run["iou"]}　{run["size"]} px'
            )
        else:
            st.info("尚未推理，请在右侧选择权重与范围")
        img = lib.image(r)
        a, b = st.columns(2)
        with a:
            show(img, "原始图像")
        with b:
            show(draw(img, r["pred"], names), phase(r))
        if mandatory(r):
            st.warning("未检出候选，请人工检查全图。未确认前不会导出空标签。")
        if run.get("views") and st.button("查看四视图投票"):
            go_to(8,r["id"])
        if r["pred"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "类别": names[p[0]],
                            "融合分数" if "views" in run else "置信度": round(p[5], 4),
                            "分级": (
                                "低"
                                if p[5] < S.cfg["low"]
                                else "高" if p[5] >= S.cfg["high"] else "中"
                            ),
                            "中心 x": round(p[1], 4),
                            "中心 y": round(p[2], 4),
                            "宽": round(p[3], 4),
                            "高": round(p[4], 4),
                        }
                        for p in r["pred"]
                    ]
                ),
                hide_index=True,
                width="stretch",
            )


def demo_reference(r):
    """仅对原图摘要相同的公开样例开放参考层，绝不写入工作标注。"""
    from quality import parse

    name = Path(r["source"]).name
    example = BASE / "sample/images" / name
    label = BASE / "sample/reference" / (Path(name).stem + ".txt")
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
    queue = S.get("queue")
    if queue and queue["sid"] == sid:
        available = {r["id"]:r for r in items}
        items = [available[i] for i in queue["ids"] if i in available]
        if st.button("退出批次 · " + queue["label"]):
            S.pop("queue")
            go_to(3)
    chosen = pick(items, S.get("review_skip", S.get("skip_done", False)))
    pos = next(i for i, item in enumerate(items) if item["id"] == chosen["id"])
    r = lib.sample(sid, chosen["id"])
    hints = suggestions(r, len(names))
    # 质检只对当前图运行，前面的图片仅用来计算重复提示。
    inspect([x for x in rows if x["id"] < r["id"]] + [r], S.cfg, S.weights, only_id=r["id"])
    left, right = st.columns([3.4, 1.1])
    with right.container(border=True):
        count = sum(row["state"] == "已确认" for row in items)
        st.markdown(f'**复核进度　{pos + 1} / {len(items)}**')
        if count == len(items):
            st.success("本批已全部确认" if queue else "本数据集已全部确认")
        st.progress(count / len(items), text=f"已确认 {count} 张　·　还剩 {len(items)-count} 张")
        advance = st.toggle("保存或确认后自动下一张", value=S.get("advance", True))
        skip = st.toggle("跳过已确认图片", value=S.get("skip_done", False), key="review_skip")
        S.advance, S.skip_done = advance, skip
        prev, nxt = neighbors(items, pos, skip)
        if not nxt:
            st.caption("后面没有待确认图片，保存后留在本图。" if skip else "已到最后一张，保存后留在本图。")
        pending = next((row for row in items if row["state"] != "已确认"), None)
        if pending and pending["id"] != r["id"] and st.button("定位首张未确认", width="stretch"):
            go_to(3, pending["id"])
        model_name = r["run"].get("model", "")
        if r["run"].get("sha256") in ai.DIGESTS:
            model_name = "RailGuard · 外部模型"
        if model_name:
            st.caption(model_name)
        st.caption(f'{r["state"]} · 版本 {r["rev"]} · 预测 {len(r["pred"])} 个')
        if mandatory(r):
            st.warning("零预测 · 请检查全图后补框或确认无目标")
            if hints:
                st.caption(f'可查看 {len(hints)} 个低分提示，分数范围为 0.20 ≤ 分数 < '
                           f'{r["run"]["conf"]:.2f}。加入草稿后仍需人工确认。')
        origin = "历史预测回放 · " if r["run"].get("replay") else ""
        st.caption(f"{origin}{phase(r)} · {review_label(r)}")
        if r["errors"] and r["original"] is not None:
            st.warning("源文件有非法行，请对照原文补齐有效框再保存。")
            st.code(r["original"])
        for tag, detail in r["issues"][:6]:
            st.caption(f"• {tag}　{detail}")
        if not r["issues"]:
            st.success("当前记录未发现异常")
        with st.expander("操作与快捷键"):
            st.markdown(
                "**P** 未标注图用 RailGuard 预标注　**N** 空图勾选无目标  \n"
                "**W** 画框　**V** 选择　**Delete** 删除  \n"
                "**滚轮** 缩放　**空格拖动** 平移  \n"
                "**F** 放大选中框　**0** 全图  \n"
                "按住 **H** 查看无遮挡的原图  \n"
                "**Q / E** 切换框　**1–9** 选择类别  \n"
                "**方向键** 移动 1 像素，按住 Shift 移动 10 像素  \n"
                "**Ctrl+Z / Y** 撤销与重做  \n"
                "**A / D** 前后切图　**Enter** 确认  \n"
                "**Ctrl+S** 保存待复核  \n"
                "拖动边中点可单向缩放。勾选跟随聚焦后，切图或换框会自动放大目标。草稿只在当前标签页暂存，请及时保存。"
            )
        if st.button("返回智能检测", width="stretch"):
            go_to(2, r["id"])
        with st.expander("原始标签与版本历史"):
            st.text(Path(r["source"]).name if demo_mode else r["source"])
            st.code(r["original"] if r["original"] is not None else "无源标签")
            if st.checkbox("读取完整历史", key=f'history_{r["id"]}'):
                st.json(lib.history(r), expanded=False)
    with left:
        # 延用原工作区的草稿键。独立试用库用路径摘要隔离，避免串用同图草稿。
        scope = Path(S.demo_root).name if demo_mode else "local"
        if not demo_mode and lib.root.resolve() != (BASE / "runtime/library").resolve():
            scope = hashlib.sha256(str(lib.root.resolve()).encode()).hexdigest()[:20]
        S.review_context = dict(
            sid=sid, id=r["id"], rev=r["rev"], root=str(lib.root.resolve()),
            prev=prev, next=nxt, advance=advance,
        )
        editor(
            img=canvas_image(str(lib.root.resolve() / r["asset"]), r["info"]["sha"]),
            names=names, boxes=r["boxes"], pred=r["pred"], id=r["id"], rev=r["rev"],
            sid=sid, sha=r["info"]["sha"], ack=S.get("review_ack"),
            quick=bool(ai.can_annotate(r, names)), rail=names == RAIL,
            hints=hints, inQueue=bool(queue and queue["sid"] == sid),
            hasPrev=prev is not None, hasNext=nxt is not None,
            scope=scope, ran=phase(r).startswith("成功"), advance=bool(advance and nxt is not None),
            reference=demo_reference(r), key="review_editor", on_change=review_event,
            default=None,
        )


def check(hard=False):
    tags = sorted({i[0] for r in rows for i in r["issues"]})
    st.caption(
        "启发式排序 · 零预测待复核和证据不足的图片优先，其余按分数排序。每类因素最多计一次，缺少模型证据不代表风险低。"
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
                    "来源": Path(r["source"]).name if demo_mode else r["source"],
                }
            )
        else:
            for tag, note in r["issues"] or [["通过", ""]]:
                if not choice or tag in choice:
                    line.append({**base, "问题": tag, "说明": note, "来源": Path(r["source"]).name if demo_mode else r["source"]})
    if not line:
        st.info("当前筛选没有记录")
        return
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
                lib.export(records, names, True, demo=demo_mode),
                "review_only.zip",
                type="primary",
            )
    with b.container(border=True):
        r = st.selectbox("按编号查看原图", records, format_func=title)
        st.caption(Path(r["source"]).name if demo_mode else r["source"])
        img = lib.image(r)
        if img is not None:
            overlay = st.checkbox("显示工作框", value=True)
            show(draw(img, r["boxes"], names) if overlay else img)
            if st.button("进入标注审核", type="primary", width="stretch"):
                go_to(3, r["id"])
        else:
            st.error("损坏文件，请核查源路径")
        for tag, note in r["issues"]:
            st.caption(f"{tag}　·　{note}")


def settings():
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("新建数据集")
        title_new = st.text_input("数据集名称")
        source = st.radio(
            "类别顺序来源", ["手动填写", "读取 YOLO 目录", "读取本地模型"], horizontal=True
        )
        if source == "手动填写":
            ns = [
                x.strip()
                for x in st.text_input("英文逗号分隔，ID 从 0 开始", ",".join(RAIL)).split(",")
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
        st.subheader("本机运行")
        st.caption(
            "将可信的 YOLO 检测 .pt 放入 models 后刷新。加载未知来源的权重存在执行恶意代码的风险。"
        )
        st.code(str(BASE))
        st.caption("配置仅在本次浏览器会话内生效；数据与标注历史保存在 runtime/library。")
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
                    flash("规则已应用")


def evaluation():
    from evaluation import panel

    panel(show, draw)


def start_queue(records,label):
    ids = [r["id"] for r in records if r["info"]["width"]]
    if ids:
        S.queue = dict(sid=sid, ids=ids, label=label)
        S.review_skip = False
        S.skip_done = False
        go_to(3,ids[0])
    st.warning("没有可读图片")


def zero_page():
    info = totals(rows)
    queue = [r for r in rows if mandatory(r)]
    st.caption("无候选比例按成功推理计算。确认过的负样本不会因再次推理而重新入队。补标统计按零预测后的净新增框计。")
    rate = "—" if info["ratio"] is None else f'{info["ratio"]:.1%}'
    for col,(k,v) in zip(st.columns(5),[("零预测比例",rate),("待强制复核",len(queue)),
            ("确认负样本",info["negatives"]),("确认补标框",info["added"]),("推理失败",info["failed"])]):
        col.metric(k,v)
    if queue and st.button("开始按队列复核",type="primary"):
        start_queue(queue,"零预测")
    status = st.radio("状态",["待强制复核","推理失败","尚未推理","全部"],horizontal=True)
    shown = [r for r in rows if status=="全部" or phase(r)==status or (status=="待强制复核" and mandatory(r))]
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


def open_workspace(demo):
    if demo:
        S.demo_root = str(Path(os.getenv("RV_DEMO_ROOT", BASE / "runtime/demos")) / uuid.uuid4().hex)
    else:
        S.pop("demo_root", None)
    for key in ("queue","dataset","newset","review_context","review_ack","msg","review_editor","last_action"):
        S.pop(key,None)
    S.page, S.focus = 0, None
    S.cfg, S.weights = DEFAULT.copy(), WEIGHTS.copy()


if "workspace_started" not in S:
    S.workspace_started = True
    if os.environ.get("RV_START_DEMO") == "1" or st.query_params.get("demo") == "1":
        open_workspace(True)
demo_mode = bool(S.get("demo_root"))
lib = Library(Path(S.get("demo_root") or os.environ.get("RV_HOME", "runtime/library")))
if demo_mode:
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
if "newset" in S:
    S.dataset = S.pop("newset")
with st.sidebar:
    st.markdown(
        """<div class="rv-brand"><svg viewBox="0 0 40 40">
    <rect width="40" height="40" rx="11" fill="#16475a"/><path d="M16 8L8 32M24 8L32 32M13 16H27M10 24H30" fill="none" stroke="#5ce9e0" stroke-width="3.2"/></svg>
    <div>Rail<span>Vision</span></div></div>""",
        unsafe_allow_html=True,
    )
    if demo_mode:
        st.caption("演示副本 · 仅含公开样例")
        st.button("恢复演示初始状态",on_click=open_workspace,args=(True,),width="stretch")
        st.button("退出演示",on_click=open_workspace,args=(False,),width="stretch")
    else:
        st.button("进入演示模式",on_click=open_workspace,args=(True,),width="stretch")
    sid = st.selectbox("当前数据集", list(sets), format_func=lambda x: sets[x][0], key="dataset")
    names = sets[sid][1]
    st.divider()
    for i in ([0,2,8,3,11,4,5,1,9,10,6] if demo_mode else [0,1,2,8,3,11,4,5,6,9,10,7]):
        name = pages[i]
        if st.button(
            name,
            icon=f":material/{icons[i]}:",
            type="primary" if S.page == i else "secondary",
            width="stretch",
        ):
            go_to(i)
    st.divider()
    st.caption("●　本地工作区　 /　 SQLite")
    st.caption(f"共 {len(names)} 类　·　RailVision 1.4")
try:
    rows = lib.review_index(sid) if S.page == 3 else lib.rows(sid)
    if S.page in (0, 1, 4, 5):
        inspect(rows, S.cfg, S.weights)
    if S.page == 3:
        st.markdown(
            '<style>.block-container{padding:2.45rem 2.5rem 0.6rem}'
            '.rv-review{padding-bottom:6px}'
            '[data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:0.54rem}'
            '.rv-review{display:flex;align-items:center;gap:15px;font-size:21px;font-weight:650}'
            '</style><div class="rv-review">标注审核 <span class="rv-k">REVIEW　/　04</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="rv-k">RAILVISION　 /　 {S.page+1:02d}</div>', unsafe_allow_html=True)
        st.title(pages[S.page])
    if "msg" in S:
        message = S.pop("msg")
        if S.page == 3:
            st.toast(message)
        elif "失败" in message and "失败 0 张" not in message:
            st.warning(message)
        else:
            st.success(message)
    from insights import fusion_panel, sensitivity, experiments
    [summary, manage, detect, review, check, lambda: check(True), evaluation, settings,
     lambda: fusion_panel(rows,lib,names,draw,show,S,go_to),
     lambda: sensitivity(draw,show), experiments, zero_page][S.page]()
except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError) as e:
    st.error(f"操作未完成，请检查输入与文件权限。{e}")
finally:
    lib.db.close()

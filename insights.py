"""1.4 的证据页只读数据库与独立验证记录，不从留出集选择阈值。"""
from pathlib import Path
import cv2
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from consensus import explain, fuse
from detector import RAIL
from store import decode
from study import ROOT, METHODS, DUAL, load, sweep, point, recommend, breakdown


def fusion_panel(rows,lib,names,draw,show,S,go_to):
    available={r["id"]:r for r in rows if len(r["run"].get("views",[]))==4}
    if not available:
        st.info("请先在智能检测中选择双模型复核并运行一次。")
        if st.button("去智能检测"):
            go_to(2)
        return
    ids=list(available)
    a,b=st.columns([1,2])
    key=a.selectbox("查看已推理图片",ids,index=ids.index(S.focus) if S.focus in ids else 0,
        format_func=lambda k: f"#{k} · {Path(available[k]['source']).name}")
    r=available[key]
    meta=r["run"]
    if meta.get("replay"):
        st.caption("历史预测回放 · 从验证记录重建投票，本次未运行模型。")
    trace=meta.get("trace")
    if trace is None:  # 1.3 保存了原始视图，按同一聚类规则还原
        trace=[x for x in explain(meta["views"],len(names)) if x["box"][5]>=meta["conf"]]
    choices=list(range(len(trace)))
    if choices:
        choice=b.selectbox("候选框 · 选择后只高亮该组成员",choices,
            format_func=lambda i:f'#{i+1}　{names[trace[i]["box"][0]]}　·　融合分数 {trace[i]["box"][5]:.3f}')
        item=trace[choice]
    else:
        b.warning("本次无候选，展示各视图全部原始框。请人工复核。")
        item=None
    sources=meta.get("sources") or [dict(model=m,flip=f) for m in
                                    ("rail_s.pt","rail_refined.pt") for f in (False,True)]
    members={x["view"]:x["raw"] for x in item["members"]} if item else {}
    img=lib.image(r)
    left,center,right=st.columns([1.25,.95,1.1])
    with left:
        for model in [2,0]:
            for slot,k in zip(st.columns(2),[model,model+1]):
                flip=sources[k]["flip"]
                view=cv2.flip(img,1) if flip else img
                boxes=([members[k]] if k in members else []) if item else meta["views"][k]
                original=[box.copy() for box in boxes]
                if flip:
                    for box in original:
                        box[1]=1-box[1]
                with slot:
                    st.markdown(f"**YOLOv8{'n' if k>=2 else 's'} · {'水平翻转' if flip else '原图'}**")
                    show(draw(view,original,names))
                    st.caption("　".join(f"{names[x[0]]} {x[5]:.3f}" for x in original[:3]) or "未投票")
    with center:
        st.markdown("**融合结果 · 原图坐标**")
        all_boxes=st.checkbox("显示全部融合候选")
        show(draw(img,r["pred"] if all_boxes or not item else [item["box"]],names))
        st.caption(f'单视图最低分 0.01　·　NMS IoU {meta["iou"]:.2f}　·　聚类 IoU 0.50')
        if st.button("审核这张图片",type="primary",width="stretch"):
            go_to(3,key)
    with right:
        if item:
            box=item["box"]
            st.metric("胜出类别 · "+names[box[0]],f"{box[5]:.3f}")
            st.info(" · ".join(item["flags"]) or "部分视图支持")
            st.write(f'参与 {len(members)} / 4　·　支持胜出类别 {item["support"]} 票')
            for cls,v in enumerate(item["votes"]):
                st.progress(min(1.,v/4),text=f"{names[cls]}　{v:.3f} ÷ 4 = {v/4:.3f}")
            st.write("加权框 cx / cy / w / h")
            st.code("  ".join(f"{v:.4f}" for v in box[1:5]))
            st.caption("仅胜出类别参与坐标加权。缺席视图按 0 分计。融合分数未经概率校准。")
    if item:
        st.dataframe(pd.DataFrame([dict(模型=sources[k]["model"],
            视图="翻转" if sources[k]["flip"] else "原图",类别=names[v[0]],原始分数=round(v[5],5),
            **{n:round(q,5) for n,q in zip(["还原 cx","还原 cy","宽","高"],v[1:5])})
            for k,v in sorted(members.items())]), hide_index=True,width="stretch")
    st.download_button("下载原始四视图与投票记录",__import__("json").dumps(dict(
        views=meta["views"],sources=sources,trace=trace),ensure_ascii=False,indent=2),
        "fusion.json")


@st.cache_data(show_spinner=False,max_entries=12)
def analysis(method,confidence,match,stamp):
    rep=load("predictions.json")[method]
    # 四视图的 Confidence 是已有 NMS 后的单视图分数下限。改变后必须重新聚类。
    if method == DUAL:
        for c in rep["cases"]:
            c["pred"]=fuse([[b for b in view if b[5]>=confidence] for view in c["views"]])
    return rep,sweep(rep,match)


def table(rows):
    t=pd.DataFrame(rows)
    for col in ["Precision","Recall","F1","AP50","zero_ratio"]:
        if col in t:
            t[col]=t[col].map(lambda x:f"{x:.2%}" if pd.notna(x) else "—")
    st.dataframe(t.rename(columns={"group":"分组","threshold":"阈值","candidates":"候选",
        "zero":"零预测图","zero_ratio":"无框率","mean":"平均 ms","p95":"P95 ms"}),
        hide_index=True,width="stretch")


def curves(curve,cut):
    df=pd.DataFrame(curve)
    fig=make_subplots(rows=2,cols=2,subplot_titles=[
        "精确率 / 召回率 / F1","误报、漏检与候选数量","零预测图片比例","Precision–Recall"],
        vertical_spacing=.22,horizontal_spacing=.09)
    colors=["#35d7c3","#6fa9ff","#ffbe63","#ff8c85","#c9a2fd","#83ded3","#70bef6","#ffbe63"]
    for i,(y,x,r,c) in enumerate([(k,"threshold",1,1) for k in ["Precision","Recall","F1"]]+
        [(k,"threshold",1,2) for k in ["FP","FN","candidates"]]+
        [("zero_ratio","threshold",2,1),("Precision","Recall",2,2)]):
        fig.add_trace(go.Scatter(x=df[x],y=df[y],mode="lines",line=dict(width=2.5,color=colors[i]),
            name=["Precision","Recall","F1","FP","FN","候选框","零预测占比","PR"][i],
            hovertemplate="%{x:.3f} · %{y:.3f}"),row=r,col=c)
        if i in (2,5,6):
            fig.add_vline(x=cut,row=r,col=c,line_dash="dot",line_color="#adbccd")
    fig.update_xaxes(title_text="分数阈值",row=1)
    fig.update_xaxes(title_text="分数阈值",row=2,col=1)
    fig.update_xaxes(title_text="Recall",row=2,col=2)
    fig.update_yaxes(title_text="Precision",row=2,col=2)
    fig.update_layout(height=510,margin=dict(t=36,b=20,l=15,r=15),
                      legend=dict(orientation="h",y=-.16),font=dict(size=14))
    st.plotly_chart(fig,use_container_width=True,theme=None)


def sensitivity(draw,show):
    src=ROOT/"predictions.json"
    if not src.exists():
        st.info("请先运行 study.py 生成验证记录")
        return
    a,b,c,d,e=st.columns([1.25,1,1,1,1])
    method=a.selectbox("固定验证集 · 96 张",[DUAL,"n","s","n + TTA","s + TTA","s + n"])
    single=method in ("n","s")
    conf=b.slider("Confidence",.01,1.,.25 if single else .01,.01,
                  disabled=not single and method!=DUAL)
    cutoff=c.slider("融合分数",.01,1.,.30,.01,disabled=single)
    match=d.slider("评估匹配 IoU",.1,.95,.5,.05)
    minimum=e.slider("最低召回率",0.,1.,.4,.01)
    cut=conf if single else cutoff
    rep,curve=analysis(method,conf if method==DUAL else .01,match,src.stat().st_mtime_ns)
    stats=point(rep,cut,match)
    st.caption("固定 NMS IoU 0.50 · 聚类 IoU 0.50 · 单模型按 Confidence 筛选，四视图先过滤单视图再聚类。其余组合使用固定原始下限 0.01。")
    for col,key in zip(st.columns(7),["Precision","Recall","F1","FP","FN","candidates","zero"]):
        value=stats[key]
        col.metric({"candidates":"候选框","zero":"零预测图"}.get(key,key),
                   f"{value:.2%}" if isinstance(value,float) else value)
    t1,t2,t3=st.tabs(["阈值策略","分类与分层","定位错误案例"])
    with t1:
        left,right=st.columns([2,1])
        with left:
            curves(curve,cut)
        with right:
            st.subheader("满足最低召回的工作点")
            suggestions=recommend(curve,minimum)
            if not suggestions:
                st.warning(f"无法满足要求。本次网格的最高召回为 {max(s['Recall'] for s in curve):.2%}。")
            for name,p in suggestions.items():
                with st.container(border=True):
                    st.markdown(f'**{name}　·　阈值 {p["threshold"]:.2f}**')
                    st.write(f'召回 {p["Recall"]:.1%}　F1 {p["F1"]:.1%}　候选 {p["candidates"]}')
            st.caption("网格为 0.01 至 1.00，间隔 0.01。候选量只能近似反映复核工作量。")
            st.download_button("导出阈值曲线",pd.DataFrame(curve).to_csv(index=False),"curve.csv")
    detail=breakdown(rep,cut,match)
    with t2:
        table(detail["classes"])
        st.caption("辅助 AP50 按保留候选的 101 点插值计算，固定 IoU 0.50，独立于当前工作点。")
        a,b=st.columns([1.5,1])
        with a:
            table(detail["groups"])
            st.caption("面积按 416 输入计算，TP/FN 按参考框分组，FP 按预测框。亮度和清晰度按验证图排名三等分。样本有限，仅作描述。")
        with b:
            axes=RAIL+["背景"]
            st.write("混淆矩阵 · 行是真值，列是预测")
            st.dataframe(pd.DataFrame(detail["confusion"],index=axes,columns=axes))
    with t3:
        a,b=st.columns(2)
        kind=a.radio("错误类型",["FN","FP"],horizontal=True)
        label=b.radio("参考或预测类别",["全部"]+RAIL,horizontal=True)
        errors=[x for x in detail["errors"] if x["kind"]==kind and label in ("全部",x["category"])]
        if errors:
            left,center,right=st.columns([1,1,1])
            frame=pd.DataFrame(errors)[["name","kind","category"]]
            with left:
                st.caption("点击错误行查看右侧原图与检测结果")
                event=st.dataframe(frame,hide_index=True,on_select="rerun",selection_mode="single-row",
                    key=f"err_{method}_{kind}_{label}_{cut}_{match}_{conf}",height=370,width="stretch")
            idx=next(iter(event.selection.rows),0)
            case=next(c for c in rep["cases"] if c["name"]==errors[idx]["name"])
            img=decode((Path("experiment/val")/case["name"]).read_bytes())
            with center:
                show(draw(img,case["gt"],RAIL),"公开参考 · "+case["name"])
            with right:
                show(draw(img,[p for p in case["pred"] if p[5]>=cut],RAIL),"当前工作点 · "+method)
        else:
            st.info("当前筛选没有对应错误记录")


def experiments():
    if not (ROOT/"ablation.json").exists():
        st.info("尚无消融实验，请执行 study.py")
        return
    exp=load("ablation.json")
    st.caption(f'{exp["device"]}　·　416 × 416　·　Batch 1　·　20 张预热，96 张固定验证图计时')
    mode=st.radio("比较方式",["统一阈值 0.30","各自验证 F1 最优"],horizontal=True)
    metric="common" if mode.startswith("统一") else "best"
    table([dict(方案=k,**x[metric],mean=round(x["mean"],2),p95=round(x["p95"],2))
           for k,x in exp["methods"].items()])
    st.caption("统一阈值方便观察相同数值下的差异。单视图与融合分数未校准。各自最优只表示本验证集网格上限。")
    if (ROOT/"benchmark.json").exists():
        st.subheader("部署延迟 · 每组预热 20 次，实测 100 次")
        result=[]
        for model,data in load("benchmark.json")["models"].items():
            for task,m in data["runs"].items():
                result.append(dict(模型=model,后端=task,文件MB=round(data["pt_bytes" if task.startswith("torch") else "onnx_bytes"]/1e6,2),
                    预处理=round(m["pre"]["mean"],2),前向=round(m["network"]["mean"],2),后处理=round(m["post"]["mean"],2),
                    平均=round(m["total"]["mean"],2),P50=round(m["total"]["p50"],2),
                    P95=round(m["total"]["p95"],2),FPS=round(m["fps"],1),
                    框一致率=f'{m["vs_torch_cpu"]["agreement"]:.2%}',分数MAE=m["vs_torch_cpu"]["score_mae"]))
        table(result)
        st.caption("毫秒 / 张。含 CPU 预处理、输入输出传输与 CPU NMS，不含磁盘解码。参考后端为 PyTorch CPU。")

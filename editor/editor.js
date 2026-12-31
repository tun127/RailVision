"use strict";
const $ = id => document.getElementById(id);
const canvas = $("board"), ctx = canvas.getContext("2d");
const send = (type, args={}) => parent.postMessage(
  {isStreamlitMessage:true, type:"streamlit:"+type, ...args}, "*"
);
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
let data, image, boxes=[], selected=-1, mode="move", drag=null, space=false;
let undoStack=[], redoStack=[], pending=null, draftKey="", saved="", lastAck="";
let width=0, height=0, zoom=1, center=[.5,.5], view, frame=0, timer, resizeFrame;
let peek=false, origins=[];
const labelAreas=[], workLabels=[];
const classButtons=Array.from($("railClasses").children);
const className=id=>data.rail?["剥落","轮轨烧伤","压溃"][id]:data.names[id];
const follow=()=>{if($("follow").checked && boxes[selected]) locate();};
const focusCanvas = () => canvas.focus({preventScroll:true});
function notice(text, warn=false) {
  clearTimeout(timer);
  $("notice").textContent=text;
  $("notice").classList.toggle("warn", warn);
  $("notice").hidden=!text;
  timer=setTimeout(()=> $("notice").hidden=true, warn?4600:1700);
}

// 视口单独管理，工作框始终保存原图归一化坐标。放大、平移、窗口变化均不改动标签。
function layout() {
  if (!image) return;
  let available=window.screen.availHeight-120;
  try { available=parent.innerHeight; } catch { /* 跨域嵌入时使用屏幕可用高度 */ }
  const overhead=document.querySelector("header").offsetHeight+$("status").offsetHeight+
                 document.querySelector("footer").offsetHeight;
  width=$("stage").clientWidth;
  height=clamp(Math.floor(available-overhead-(data.inQueue?223:166)),220,850);
  if(!width) return;
  const dpr=Math.min(2,window.devicePixelRatio||1);
  canvas.style.width=width+"px";
  canvas.style.height=height+"px";
  canvas.width=Math.round(width*dpr);
  canvas.height=Math.round(height*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
  position();
  send("setFrameHeight",{height:document.body.offsetHeight+4});
}
function scheduleLayout() {
  cancelAnimationFrame(resizeFrame);
  resizeFrame=requestAnimationFrame(layout);
}
function position() {
  const scale=zoom*Math.min(width/image.width,height/image.height);
  const w=image.width*scale, h=image.height*scale;
  const offset=(size,total,c)=>size<=total?(total-size)/2:clamp(total/2-size*c,total-size,0);
  view={w,h,x:offset(w,width,center[0]),y:offset(h,height,center[1])};
  center=[(width/2-view.x)/w,(height/2-view.y)/h];
  $("fit").textContent=Math.round(zoom*100)+"%";
  $("in").disabled=zoom>=16;
  $("out").disabled=zoom<=1;
  requestPaint();
}
function adjustZoom(factor,x=width/2,y=height/2) {
  if(!image || drag || pending) return;
  const z=clamp(zoom*factor,1,16);
  // 令鼠标指向的原图像素在缩放前后保持不动。
  center=[(x-view.x+(width/2-x)*zoom/z)/view.w,(y-view.y+(height/2-y)*zoom/z)/view.h];
  zoom=z;
  position();
}
function locate() {
  const b=boxes[selected];
  if (!b || drag || pending) return;
  zoom=clamp(.5*Math.min(width/(b[3]*view.w),height/(b[4]*view.h))*zoom,1,16);
  center=[b[1],b[2]];
  position();
}
function screenPoint(e) {
  const rect=canvas.getBoundingClientRect();
  return [e.clientX-rect.left,e.clientY-rect.top];
}
function original(x,y) {
  return [clamp((x-view.x)/view.w,0,1),clamp((y-view.y)/view.h,0,1)];
}
function rect(b) {
  const w=b[3]*view.w,h=b[4]*view.h;
  const x=view.x+b[1]*view.w-w/2,y=view.y+b[2]*view.h-h/2;
  return [x,y,x+w,y+h];
}
function corners(b) {
  const [x,y,r,s]=rect(b);
  return [[x,y],[r,y],[r,s],[x,s]];
}
function edgeHandles(b) {
  const [l,t,r,s]=rect(b), x=(l+r)/2, y=(t+s)/2;
  return [[l,y],[x,t],[r,y],[x,s]].map((p,k)=>
    (k%2?r-l:s-t)>=28 ? p : null);
}
function outline(b,i,layer) {
  const [x,y,r,s]=rect(b);
  if (r<0 || s<0 || x>width || y>height) return;
  const active=layer==="work" && selected===i;
  const color=layer==="ai"||layer==="weak"?"#ffd070":layer==="ref"?"#e6b2ff":active?"#55ffe1":"#65bdff";
  ctx.lineWidth=2;
  ctx.fillStyle=ctx.strokeStyle=color;
  ctx.setLineDash(layer==="work"?[]:[6,4]);
  const pad=layer==="ref"?3:0;
  ctx.strokeRect(x-pad,y-pad,r-x+pad*2,s-y+pad*2);
  ctx.setLineDash([]);
  if (active) {
    const n=Math.min(8,Math.max(4,Math.min(r-x,s-y)/3));
    for (const [a,d] of corners(b)) ctx.fillRect(a-n/2,d-n/2,n,n);
    for (const p of edgeHandles(b)) if(p) ctx.fillRect(p[0]-3,p[1]-3,6,6);
  }
  const title=className(b[0]);
  const label=layer==="weak"?"提示 "+title+" "+b[5].toFixed(3):
    layer==="ai"?"AI "+title+" "+b[5].toFixed(2):layer==="ref"?"参考 "+title:
    "#"+(i+1)+" "+title+(b[5]?.track?" · ID "+b[5].track:"");
  ctx.font="bold 12px sans-serif";
  const w=ctx.measureText(label).width+10;
  // 工作框、预测和参考同时出现时，优先为标签选择不遮住其它文字的位置。
  const above=[x,y-23],below=[x,s+4],right=[r+7,y],leftSide=[x-w-7,y];
  const places=layer==="ref"?[right,leftSide,below,above]:
    layer==="ai"||layer==="weak"?[below,leftSide,right,above]:[above,below,right,leftSide];
  const free=([u,v])=>u>=0 && u+w<=width && v>=0 && v+19<=height &&
    !labelAreas.some(([l,t,r,s])=>u<r && u+w>l && v<s && v+19>t);
  const [u,v]=places.find(free) || places[0];
  const left=clamp(u,0,width-w), top=clamp(v,0,height-19);
  labelAreas.push([left,top,left+w,top+19]);
  if(layer==="work") workLabels.unshift({left,top,w,i});
  ctx.fillRect(left,top,w,19);
  ctx.fillStyle="#07162b";
  ctx.fillText(label,left+5,top+14);
}
function requestPaint() {
  if (!frame) frame=requestAnimationFrame(paint);
}
function paint() {
  frame=0;
  ctx.clearRect(0,0,width,height);
  if (!image || !view) return;
  ctx.drawImage(image,view.x,view.y,view.w,view.h);
  if (peek) return;
  labelAreas.length=workLabels.length=0;
  if ($("ghost").checked) data.pred.forEach((b,i)=>outline(b,i,"ai"));
  const weak=+$("weak").value;
  if ($("preview").checked && data.hints[weak] && !origins.includes(weak))
    outline(data.hints[weak],weak,"weak");
  boxes.forEach((b,i)=>{ if (selected!==i) outline(b,i,"work"); });
  if (boxes[selected]) outline(boxes[selected],selected,"work");
  if ($("reference").checked) data.reference.forEach((b,i)=>outline(b,i,"ref"));
  paintGeometry();
  const b=boxes[selected];
  // 只为未改动的模型框显示模型分数，人工修改后避免把分数归给新框。
  const pred=b && data.pred.find(p=>p.length>5 && b.slice(0,5).every((v,k)=>Math.abs(v-p[k])<1e-6));
  $("counter").textContent=boxes.length+" 个框"+(b?"　#"+(selected+1)+" · "+
    Math.round(b[3]*image.width)+" × "+Math.round(b[4]*image.height)+" px":"")+(pred?"　AI "+pred[5].toFixed(2):"");
}

// 只在一次完整编辑结束时写草稿和撤销栈。浏览器不缓存图像或完整预测记录。
function snapshot() {return {boxes:structuredClone(boxes),selected,origins:origins.slice()};}
function storeDraft() {
  const json=JSON.stringify(boxes);
  const dirty=json!==saved || sketch.length>0;
  $("draft").textContent=dirty?"草稿已暂存":"";
  try {
    if (dirty) localStorage.setItem(draftKey,JSON.stringify({boxes,origins,sketch,shapeTool,sketchClass:+$("cls").value}));
    else localStorage.removeItem(draftKey);
  } catch { if (dirty) $("draft").textContent="未暂存，请及时保存"; }
}
// 仅当工作框来自相同提示，或与提示几乎重合时，阻止再次加入。
function alreadyAdded(index) {
  const b=data.hints[index];
  if (!b || origins.includes(index)) return true;
  return boxes.some(a=>{
    const w=Math.min(a[1]+a[3]/2,b[1]+b[3]/2)-Math.max(a[1]-a[3]/2,b[1]-b[3]/2);
    const h=Math.min(a[2]+a[4]/2,b[2]+b[4]/2)-Math.max(a[2]-a[4]/2,b[2]-b[4]/2);
    return w>0 && h>0 && w*h/(a[3]*a[4]+b[3]*b[4]-w*h)>.92;
  });
}
function sync() {
  const busy=!!pending || !image;
  document.body.classList.toggle("busy",busy);
  const empty=boxes.length===0;
  const old=$("negative").hidden;
  $("negative").hidden=!empty;
  if(old!==!empty) scheduleLayout();
  if(!empty) $("emptyOK").checked=false;
  $("target").replaceChildren(new Option("未选中","-1"),...boxes.map((b,i)=>
    new Option("#"+(i+1)+" "+className(b[0]),i)));
  $("target").value=selected;
  if(boxes[selected]) $("cls").value=boxes[selected][0];
  classButtons.forEach((btn,i)=>{
    btn.disabled=busy;
    btn.classList.toggle("on",+$("cls").value===i);
    btn.setAttribute("aria-pressed",String(+$("cls").value===i));
  });
  $("annotate").hidden=!data.quick;
  $("annotate").disabled=busy || !data.quick || !empty || saved!==JSON.stringify(boxes);
  $("follow").disabled=busy;
  for(const id of ["add","move"]) $(id).classList.toggle("on",mode===id);
  for(const id of ["save","confirm","add","move","cls","target","emptyOK"]) $(id).disabled=busy;
  $("target").disabled=busy || empty;
  $("restore").disabled=busy || !data.ran || !data.pred.length;
  const preview=$("preview").checked;
  $("preview").disabled=$("weak").disabled=busy;
  $("weak").hidden=$("adopt").hidden=!preview;
  const used=preview && alreadyAdded(+$("weak").value);
  $("adopt").disabled=busy || used;
  $("adopt").textContent=used?"已有对应框":"加入草稿";
  $("locate").disabled=$("del").disabled=busy || selected<0;
  $("undo").disabled=busy || !undoStack.length;
  $("redo").disabled=busy || !redoStack.length;
  $("prev").disabled=busy || !data.hasPrev;
  $("next").disabled=busy || !data.hasNext;
  $("save").textContent=data.advance?"待复核并下一张":"保存待复核";
  const reviewed=data.confirmed && JSON.stringify(boxes)===saved;
  $("compare").textContent=$("overlays").hidden ?
    ($("ghost").checked || $("reference").checked ? "对照中 ▾":"对照 ▾") : "收起对照 ▴";
  $("confirm").disabled=busy || (reviewed && !data.advance);
  $("confirm").textContent=reviewed ? (data.advance?"下一张 →":"已确认 ✓") :
    (data.advance?"确认并下一张 →":"确认标注 ✓");
  $("hint").textContent=pending?"处理中，请稍候…":mode==="add"?"拖动绘制 · Esc 取消":
    preview && !used?"黄色虚线仅作提示 · 请核对全图":
    $("reference").checked?"紫色参考框仅供比对":reviewed?(data.advance?"已确认 · Enter 下一张":"已确认"):
    empty?"W 画框 · N 无目标 · Enter 确认":"Q/E 换框 · H 原图 · Enter 确认";
  shapeSync(busy);
  canvas.style.cursor=space?"grab":mode==="add"||shapeTool?"crosshair":"default";
  requestPaint();
}
function changed(before) {
  if (JSON.stringify(before.boxes)!==JSON.stringify(boxes)) {
    notice("");
    undoStack.push(before);
    if (undoStack.length>60) undoStack.shift();
    redoStack=[];
    storeDraft();
  }
  sync();
}
function restoreStep(from,to) {
  if (!from.length) return;
  notice("");
  to.push(snapshot());
  ({boxes,selected,origins}=from.pop());
  mode="move";
  storeDraft();
  sync();
}
function choose(i) {
  mode="move";
  selected=i;
  sync();
}
function setClass(id) {
  if (id<0 || id>=data.names.length) return;
  $("cls").value=id;
  if (selected<0) {if(shapeTool)storeDraft();sync();return;}
  const before=snapshot();
  boxes[selected][0]=id;
  changed(before);
}
function moveBox(b,x,y) {
  b[1]=clamp(x,b[3]/2,1-b[3]/2);
  b[2]=clamp(y,b[4]/2,1-b[4]/2);
}
function hit(x,y) {
  if (selected>=0) {
    // 小框中心优先移动，四角按最近距离选择，防止一个手柄遮住整个目标。
    const b=boxes[selected];
    const radius=Math.min(10,Math.min(b[3]*view.w,b[4]*view.h)*.4);
    const pts=corners(b);
    const dist=pts.map(([a,d])=>Math.hypot(a-x,d-y));
    const k=dist.indexOf(Math.min(...dist));
    if (dist[k]<=radius) return {index:selected,corner:k};
    // 窄框保留中间的移动区域，只在有足够空间的边中点显示手柄。
    const edge=edgeHandles(b).findIndex((p,k)=>p &&
      Math.hypot(x-p[0],y-p[1])<=Math.min(8,(k%2?b[4]*view.h:b[3]*view.w)*.35));
    if(edge>=0) return {index:selected,edge};
  }
  let index=-1,score=Infinity;
  boxes.forEach((b,i)=>{
    const [l,t,r,s]=rect(b);
    const d=Math.hypot(Math.max(l-x,0,x-r),Math.max(t-y,0,y-s));
    const cost=d*10+b[3]*b[4];
    if(d<=4 && cost<=score) {score=cost;index=i;}
  });
  if(index<0) {
    const tag=workLabels.find(t=>x>=t.left && x<=t.left+t.w && y>=t.top && y<=t.top+19);
    if(tag) return {index:tag.i,label:true};
  }
  return {index};
}
canvas.onpointerdown=e=>{
  if(!image || pending || drag || peek || ![0,1].includes(e.button)) return;
  e.preventDefault();
  focusCanvas();
  canvas.setPointerCapture(e.pointerId);
  const [x,y]=screenPoint(e);
  const state={id:e.pointerId,x,y};
  if (space || e.button===1) {
    drag={...state,pan:center.slice()};
    canvas.style.cursor="grabbing";
    return;
  }
  if(shapeTool){
    if(x<view.x||x>view.x+view.w||y<view.y||y>view.y+view.h)return;
    const p=original(x,y);
    if(!sketch.some(q=>Math.hypot(q[0]-p[0],q[1]-p[1])<1e-7)){
      sketch.push(shapeTool==="pose"?[...p,2]:p);
      redoPoints=[];savePoints();
    }
    return;
  }
  if(mode==="move" && selected>=0){
    const m=boxes[selected][5],points=m?.pose||m?.polygon;
    const vertex=points?.findIndex(([a,b,v])=>v!==0&&Math.hypot(view.x+a*view.w-x,view.y+b*view.h-y)<8);
    if(vertex>=0){drag={...state,before:snapshot(),vertex};return;}
  }
  if (mode==="add") {
    if (x<view.x || x>view.x+view.w || y<view.y || y>view.y+view.h) return;
    const anchor=original(x,y);
    drag={...state,anchor,before:snapshot()};
    boxes.push([+$("cls").value,...anchor,0,0]);
    origins.push(null);
    selected=boxes.length-1;
  } else {
    const {index,corner,edge,label}=hit(x,y);
    selected=index;
    if(label) {sync();follow();return;}
    if(index>=0) {
      drag={...state,before:snapshot(),edge};
      if(corner!==undefined) drag.anchor=original(...corners(boxes[index])[(corner+2)%4]);
    }
  }
  requestPaint();
};
canvas.onpointermove=e=>{
  if (!image || pending) return;
  const [x,y]=screenPoint(e);
  if(!drag) {
    const {index,corner,edge,label}=hit(x,y);
    canvas.style.cursor=space?"grab":mode==="add"||shapeTool?"crosshair":label?"pointer":
      edge!==undefined?(edge%2?"ns-resize":"ew-resize"):corner!==undefined?
      (corner%2?"nesw-resize":"nwse-resize"):index>=0?"move":"default";
    return;
  }
  if(drag.id!==e.pointerId) return;
  const dx=(x-drag.x)/view.w,dy=(y-drag.y)/view.h;
  if(drag.pan) {
    center=[drag.pan[0]-dx,drag.pan[1]-dy];
    position();
    return;
  }
  const b=boxes[selected];
  if(drag.vertex!==undefined){
    const p=(b[5].polygon||b[5].pose)[drag.vertex];
    p.splice(0,2,...original(x,y));boundShape(b);requestPaint();return;
  }
  if(drag.edge!==undefined) {
    // 从拖动起点计算增量，只改变一个方向，另一边固定且不允许翻转。
    const prev=drag.before.boxes[selected], axis=drag.edge%2, k=axis+1;
    const lo=prev[k]-prev[k+2]/2, hi=prev[k]+prev[k+2]/2;
    const step=axis?dy:dx, pixel=1/(axis?image.height:image.width);
    const left=drag.edge<2?clamp(lo+step,0,hi-pixel):lo;
    const right=drag.edge<2?hi:clamp(hi+step,lo+pixel,1);
    b[k]=(left+right)/2;
    b[k+2]=right-left;
  } else if(drag.anchor) {
    const [a,d]=drag.anchor, [u,v]=original(x,y);
    boxes[selected]=[b[0],(a+u)/2,(d+v)/2,Math.abs(u-a),Math.abs(v-d)];
  } else {
    const prev=drag.before.boxes[selected];
    moveBox(b,prev[1]+dx,prev[2]+dy);
  }
  updateGeometry(boxes[selected],drag.before.boxes[selected]);
  requestPaint();
};
function finish(cancel=false) {
  const action=drag;
  drag=null;
  if(!action || action.pan) {if(image) sync(); return;}
  const b=boxes[selected];
  if(cancel || !b || b[3]*image.width<.999 || b[4]*image.height<.999) {
    ({boxes,selected,origins}=action.before);
    if(!cancel) notice("请至少画出 1 × 1 个原图像素",true);
  }
  mode="move";
  changed(action.before);
}
canvas.onpointerup=e=>{if(drag?.id===e.pointerId) finish(); else if(!drag && image) sync();};
canvas.onpointercancel=canvas.onlostpointercapture=e=>{if(drag?.id===e.pointerId) finish(true);};
canvas.onwheel=e=>{
  if(!e.deltaY || e.ctrlKey || e.metaKey) return;
  e.preventDefault();
  adjustZoom(e.deltaY<0?1.25:.8,...screenPoint(e));
};
canvas.ondblclick=()=>{if(shapeTool && sketch.length)finishShape();else if(selected>=0) locate();};
window.addEventListener("blur",()=>{
  space=false;
  if(peek) {peek=false;requestPaint();}
  if(drag) finish(true);
});

function submit(action) {
  if(shapeTool && !["prev","next"].includes(action))return notice("请先完成绘制或按 Esc 取消",true);
  if(!image || pending || drag || $(action).disabled) return;
  if(action==="confirm" && data.confirmed && JSON.stringify(boxes)===saved) action="next";
  if(action==="confirm" && !boxes.length && !$("emptyOK").checked) {
    $("hint").textContent="请先勾选“确认为无目标”";
    notice("空图需勾选“确认为无目标”",true);
    return;
  }
  const token=crypto.randomUUID();
  if(action==="annotate") notice("RailGuard 推理中，首次加载需要几秒…");
  pending={token,key:draftKey,write:action==="confirm" || action==="save"};
  sync();
  send("setComponentValue",{dataType:"json",value:{
    action,id:data.id,rev:data.rev,token,boxes:boxes.map(b=>b.slice(0,5)),shapes:boxes.map(b=>b[5]||{}),negative:$("emptyOK").checked,
    origins:origins.some(k=>k!==null)?origins:null
  }});
}
const tools={
  annotate:()=>submit("annotate"),
  move:()=>choose(selected),
  add:()=>{mode="add";selected=-1;sync();},
  del:()=>{
    if (selected<0) return;
    const before=snapshot();
    boxes.splice(selected,1);
    origins.splice(selected,1);
    selected=-1;
    changed(before);
  },
  undo:()=>restoreStep(undoStack,redoStack), redo:()=>restoreStep(redoStack,undoStack),
  restore:()=>{
    const before=snapshot();
    boxes=attach(data.pred,data.pred_shapes);
    origins=boxes.map(()=>null);
    selected=boxes.length?0:-1;
    mode="move";
    changed(before);
  },
  adopt:()=>{
    const k=+$("weak").value;
    if(!$("preview").checked || alreadyAdded(k)) return;
    const before=snapshot();
    boxes.push(data.hints[k].slice(0,5));
    origins.push(k);
    selected=boxes.length-1;
    mode="move";
    changed(before);
    notice("已加入草稿，可调整位置和类别。确认前请检查全图。");
  },
  in:()=>adjustZoom(1.25), out:()=>adjustZoom(.8),
  fit:()=>{zoom=1;center=[.5,.5];position();}, locate,
  prev:()=>submit("prev"),next:()=>submit("next"),
  save:()=>submit("save"),confirm:()=>submit("confirm")
};
classButtons.forEach((btn,i)=>btn.onclick=()=>{
  if(!drag && !pending && image) {setClass(i);focusCanvas();}
});
$("follow").onchange=()=>{if($("follow").checked) follow();else tools.fit();focusCanvas();};
for(const [id,fn] of Object.entries(tools)) $(id).onclick=e=>{
  if((id==="confirm" || id==="save") && e.detail>1) return;
  if(!drag && !pending && image) {
    if(shapeTool && ["undo","redo"].includes(id))stepPoint(id==="redo");
    else fn();
    focusCanvas();
  }
};
$("cls").onchange=()=>{setClass(+$("cls").value);focusCanvas();};
$("target").onchange=()=>{choose(+$("target").value);follow();focusCanvas();};
function setCompare(open) {
  $("overlays").hidden=!open;
  $("compare").setAttribute("aria-expanded", String(open));
}
$("compare").onclick=()=>{
  setCompare($("overlays").hidden);
  sync();
  scheduleLayout();
  focusCanvas();
};
$("ghost").onchange=$("reference").onchange=()=>{sync();focusCanvas();};
$("preview").onchange=$("weak").onchange=()=>{sync();scheduleLayout();focusCanvas();};
$("emptyOK").onchange=focusCanvas;
const arrows={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
document.addEventListener("keydown",e=>{
  if(e.isComposing || !image || e.altKey) return;
  const key=e.key.toLowerCase();
  const ctrl=e.ctrlKey || e.metaKey;
  if(ctrl && key==="s") e.preventDefault();
  if(pending) return;
  if(shapeTool && !e.target.closest("input,select")){
    if(key==="enter" && !e.repeat)finishShape();
    if(key==="escape")cancelShape();
    if(key==="backspace" || (ctrl && key==="z" && !e.shiftKey))stepPoint(false);
    if(ctrl && (key==="y" || (key==="z" && e.shiftKey)))stepPoint(true);
    if(ctrl && key==="s")notice("顶点已暂存，完成绘制后可保存到项目");
    if(/^[1-9]$/.test(key))setClass(+key-1);
    if(key===" ")space=true;
    e.preventDefault();return;
  }
  if(e.key==="Escape") {finish(true);choose(-1);focusCanvas();return;}
  if(drag || peek || e.target.closest("select,input,button")) return;
  const delta=arrows[e.key];
  if(e.repeat && !delta) {if(key===" ") e.preventDefault();return;}
  if(ctrl) {
    if(key==="d"){e.preventDefault();$("copy").click();return;}
    if(!["s","z","y"].includes(key)) return;
    $(key==="s"?"save":key==="y"||e.shiftKey?"redo":"undo").click();
  } else if(key==="n" && !boxes.length) {
    $("emptyOK").checked=!$("emptyOK").checked;
    notice($("emptyOK").checked?"已勾选无目标，按 Enter 确认":"已取消无目标");
  } else if(key==="h") {
    peek=true;
    requestPaint();
  } else if(key===" ") {
    space=true;
    canvas.style.cursor="grab";
  } else if(delta && selected>=0) {
    const b=boxes[selected],before=snapshot(),step=e.shiftKey?10:1;
    moveBox(b,b[1]+delta[0]*step/image.width,b[2]+delta[1]*step/image.height);
    updateGeometry(b,before.boxes[selected]);changed(before);
  } else if((key==="q" || key==="e") && boxes.length) {
    choose(selected<0?0:(selected+(key==="q"?-1:1)+boxes.length)%boxes.length);
    follow();
  } else if(/^[1-9]$/.test(key)) {
    setClass(+key-1);
  } else {
    const id=({a:"prev",d:"next",p:"annotate",w:"add",v:"move",f:"locate","0":"fit",
      delete:"del",backspace:"del",enter:"confirm","+":"in","=":"in","-":"out"})[key];
    if(!id) return;
    $(id).click();
  }
  e.preventDefault();
});
document.addEventListener("keyup",e=>{
  if(e.key===" ") {space=false;canvas.style.cursor="default";}
  if(e.key.toLowerCase()==="h") {peek=false;requestPaint();}
});

function loadImage(a) {
  const key="rv-draft-v1:"+[a.scope,a.sid,a.id,a.rev,a.sha,JSON.stringify(a.names)].join(":");
  const ack=a.ack;
  const fresh=ack && ack.token!==lastAck && pending?.token===ack.token;
  const resumeFocus=!!pending;
  if(fresh) {
    lastAck=ack.token;
    if(pending?.token===ack.token) {
      if (ack.ok && pending.write) {
        try {localStorage.removeItem(pending.key);} catch {}
      }
      pending=null;
    }
    if(ack.error || ack.note) notice(ack.error||ack.note,!ack.ok);
  }
  data=a;
  data.hints ??= [];
  if(key===draftKey && image) {
    if(!drag) sync();
    scheduleLayout();
    if(resumeFocus) focusCanvas();
    return;
  }
  pending=null;
  drag=null;
  peek=space=false;
  draftKey=key;
  delete document.body.dataset.ready;
  if(!fresh) notice("");
  $("emptyOK").checked=$("reference").checked=false;
  $("preview").checked=false;
  $("weak").replaceChildren(...data.hints.map((b,i)=>
    new Option("#"+(i+1)+" "+className(b[0])+" · "+b[5].toFixed(3),i)));
  $("suggestions").hidden=!data.hints.length;
  $("ghostLabel").hidden=$("restore").hidden=!a.pred.length;
  $("refLabel").hidden=!a.reference?.length;
  $("compare").hidden=$("refLabel").hidden && $("ghostLabel").hidden;
  if($("compare").hidden) setCompare(false);
  $("ghost").disabled=!a.ran;
  if(!a.ran || !a.pred.length) $("ghost").checked=false;
  $("railClasses").hidden=!a.rail;
  $("cls").hidden=!!a.rail;
  const prevClass=$("cls").selectedOptions[0]?.text;
  $("cls").replaceChildren(...a.names.map((n,i)=>new Option(n,i)));
  if(a.names.includes(prevClass)) $("cls").value=a.names.indexOf(prevClass);
  image=null;
  ctx.clearRect(0,0,width,height);
  resetTool();
  a.boxes=attach(a.boxes,a.shapes);
  saved=JSON.stringify(a.boxes);
  boxes=structuredClone(a.boxes);
  origins=boxes.map(()=>null);
  try {
    const raw=JSON.parse(localStorage.getItem(key));
    const restored=Array.isArray(raw)?raw:raw?.boxes;
    if(Array.isArray(restored) && restored.every(b=>Array.isArray(b) && [5,6].includes(b.length) &&
        b.slice(0,5).every(Number.isFinite) && Number.isInteger(b[0]) && a.names[b[0]]!==undefined)) {
      boxes=restored;
      origins=Array.isArray(raw.origins) && raw.origins.length===boxes.length &&
        raw.origins.every(k=>k===null || (Number.isInteger(k) && data.hints[k]))?
        raw.origins:boxes.map(()=>null);
      if(["polygon","pose"].includes(raw.shapeTool) && Array.isArray(raw.sketch) &&
          raw.sketch.length && raw.sketch.every(p=>Array.isArray(p) &&
          p.length===(raw.shapeTool==="pose"?3:2) && p.every(Number.isFinite))){
        shapeTool=raw.shapeTool;sketch=raw.sketch;
        if(a.names[raw.sketchClass]!==undefined)$("cls").value=raw.sketchClass;
      }
      notice("已恢复本机的未提交草稿");
    }
  } catch { /* 禁止浏览器存储时仍可正常手动保存。 */ }
  undoStack=JSON.stringify(boxes)===saved?[]:[{boxes:structuredClone(a.boxes),selected:-1,
    origins:a.boxes.map(()=>null)}];
  redoStack=[];
  selected=!shapeTool && boxes.length?0:-1;
  mode=a.manual && !shapeTool && !boxes.length ? "add" : "move";
  zoom=1;
  center=[.5,.5];
  sync();
  const next=new Image();
  next.onload=()=>{
    if(draftKey!==key) return;
    image=next;
    sync();
    storeDraft();
    layout();
    follow();
    document.body.dataset.ready=a.id;
    // Streamlit 首次渲染时 iframe 可能仍为 0 高度或正在切换。
    // 仅在焦点空闲时重试，不能抢用户已点选的下拉框或侧栏控件。
    function claimFocus() {
      if(draftKey!==key || image!==next || document.activeElement!==document.body) return;
      try {
        const host=parent.document;
        if(host.activeElement!==host.body && host.activeElement!==window.frameElement) return;
      } catch { /* 跨域时仅检查本画布的焦点。 */ }
      focusCanvas();
    }
    requestAnimationFrame(claimFocus);
    for (const delay of [90,220,450]) setTimeout(claimFocus,delay);
  };
  next.onerror=()=>notice("图像加载失败，请重新选择图片",true);
  next.src=a.img;
}
window.addEventListener("message",e=>{
  if(e.source===parent && e.data?.type==="streamlit:render") loadImage(e.data.args);
});
window.onresize=scheduleLayout;
try {parent.addEventListener("resize",scheduleLayout);} catch {}

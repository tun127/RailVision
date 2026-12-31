// 几何数据只在画布内部附到数组第六项，保存时拆回原图坐标和属性。
let sketch=[], redoPoints=[], shapeTool="";
const options=["occluded","truncated","difficult"];
function attach(list,meta) {
  return list.map((b,i)=>meta?.[i] && Object.keys(meta[i]).length ?
    [...b.slice(0,5),structuredClone(meta[i])] : b.slice(0,5));
}
function updateGeometry(b,base) {
  if(!base?.[5]) return;
  b[5]=structuredClone(base[5]);
  const m=b[5];
  if(m.classify) { b.splice(1,4,.5,.5,1,1);return; }
  // 始终由拖动前的坐标计算，避免反复缩放产生累积误差。
  for(const p of m.polygon||m.pose||[]) {
    if(p[2]===0) continue;
    for(let j=0;j<2;j++)
      p[j]=clamp(b[j+1]+(p[j]-base[j+1])*b[j+3]/base[j+3],0,1);
  }
}
function paintGeometry() {
  function path(pts,closed,active) {
    ctx.save();
    ctx.strokeStyle=ctx.fillStyle=active?"#ffcd5c":"#5bece1";
    ctx.lineWidth=2;
    ctx.beginPath();
    pts.forEach(([u,v])=>ctx.lineTo(view.x+u*view.w,view.y+v*view.h));
    if(closed) {ctx.closePath();ctx.stroke();ctx.globalAlpha=.14;ctx.fill();ctx.globalAlpha=1;}
    pts.forEach(([u,v,t],i)=>{
      if(t===0)return;
      const x=view.x+u*view.w,y=view.y+v*view.h;
      ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();
      if(!closed) ctx.fillText(i+1,x+6,y-6);
    });
    ctx.restore();
  }
  boxes.forEach((b,i)=>{
    const m=b[5];
    if(m?.polygon || m?.pose)path(m.polygon||m.pose,!!m.polygon,i===selected);
  });
  if(sketch.length)path(sketch,shapeTool==="polygon",true);
}
function shapeSync(busy){
  const b=boxes[selected],m=b?.[5]||{};
  for(const id of options) $(id).checked=!!m[id];
  if(document.activeElement!==$("track"))$("track").value=m.track||"";
  for(const el of $("attrs").querySelectorAll("input,button"))el.disabled=busy||!b;
  for(const id of ["polygon","pose","classify","more"]) $(id).disabled=busy;
  $("done").hidden=$("cancelShape").hidden=!shapeTool;
  if(shapeTool){
    for(const id of ["move","add","classify","target","del","adopt","restore","save","confirm","annotate","emptyOK","polygon","pose"])
      $(id).disabled=true;
    $("done").disabled=busy || sketch.length<(shapeTool==="polygon"?3:1);
    $("cancelShape").disabled=busy;
    $("undo").disabled=busy || !sketch.length;
    $("redo").disabled=busy || !redoPoints.length;
    $("done").textContent="完成绘制 · "+sketch.length;
    $("hint").textContent="Enter 完成 · 退格撤点 · Esc 取消";
  }
  if(boxes[0]?.[5]?.classify){
    for(const id of ["add","polygon","pose","copy","adopt"]) $(id).disabled=true;
  }
  for(const id of ["polygon","pose"])$(id).classList.toggle("on",shapeTool===id);
}
function resetTool(){sketch=[];redoPoints=[];shapeTool="";}
function savePoints(){storeDraft();sync();scheduleLayout();}
function stepPoint(redo){
  const from=redo?redoPoints:sketch,to=redo?sketch:redoPoints;
  if(from.length)to.push(from.pop());
  savePoints();
}
function cancelShape(){resetTool();savePoints();focusCanvas();}
$("cancelShape").onclick=cancelShape;
function startShape(kind){
  if(drag||pending||shapeTool) return;
  sketch=[];shapeTool=kind;mode="move";selected=-1;
  sync();scheduleLayout();focusCanvas();
  notice("逐点单击 · Enter 完成 · 退格撤点 · Esc 取消");
}
function finishShape(){
  if(!shapeTool||pending) return;
  const isPoly=shapeTool==="polygon";
  if(sketch.length<(isPoly?3:1))return notice("点数不足",true);
  const before=snapshot(),m={[shapeTool]:sketch};
  const b=[+$("cls").value,.5,.5,1,1,m];
  boundShape(b);
  boxes.push(b);origins.push(null);selected=boxes.length-1;
  resetTool();changed(before);scheduleLayout();focusCanvas();
}
function boundShape(b){
  const pts=(b[5].polygon||b[5].pose).filter(p=>p[2]!==0);
  if(!pts.length)return;
  for(let j=0;j<2;j++){
    const axis=pts.map(p=>p[j]);
    const lo=Math.min(...axis),hi=Math.max(...axis);
    const dim=Math.max(hi-lo,1/(j?image.height:image.width));
    b[1+j]=clamp((lo+hi)/2,dim/2,1-dim/2);
    b[3+j]=dim;
  }
}
function editSelected(change){
  if(!boxes[selected]||drag||pending||shapeTool)return;
  const before=snapshot(),b=boxes[selected];
  b[5]??={};
  change(b);
  changed(before);focusCanvas();
}
$("track").onchange=()=>editSelected(b=>{
  const t=$("track").value;
  if(!t){delete b[5].track;return;}
  if(!Number.isSafeInteger(+t)||+t<1||boxes.some((o,i)=>i!==selected&&o[5]?.track===+t)){
    $("track").value=b[5].track||"";
    notice("跟踪 ID 必须为本图未占用的正整数",true);return;
  }
  b[5].track=+t;
});
for(const id of options)$(id).onchange=()=>editSelected(b=>b[5][id]=$(id).checked);
$("more").onclick=()=>{$("attrs").hidden=!$("attrs").hidden;scheduleLayout();};
$("copy").onclick=()=>editSelected(b=>{
  if(b[5].classify)return;
  const copy=structuredClone(b);
  moveBox(copy,b[1]+.025,b[2]+.025);
  updateGeometry(copy,b);delete copy[5].track;
  boxes.push(copy);origins.push(null);selected=boxes.length-1;
});
$("polygon").onclick=()=>startShape("polygon");
$("pose").onclick=()=>startShape("pose");
$("done").onclick=finishShape;
$("classify").onclick=()=>{
  if(boxes.length||shapeTool||drag)return notice("请先切换至空白图，整图分类单独使用",true);
  const before=snapshot();
  boxes.push([+$("cls").value,.5,.5,1,1,{classify:true}]);
  selected=0;origins.push(null);mode="move";changed(before);focusCanvas();
};

// 组件就绪时必须已经安装所有绘图工具。
send("componentReady",{apiVersion:1});
send("setFrameHeight",{height:600});

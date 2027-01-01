"use strict";

// The file:// package and copies hosted elsewhere never contact the GPU service.
const localService=["http:","https:"].includes(location.protocol)
  && ["127.0.0.1","localhost","[::1]"].includes(location.hostname);
const userInput=s=>customPhotos.has(s.photo)||s.style==="custom"||s.refs.length!==3;
let liveJob=null;
let showLiveMask=false;

function liveDecision(p){
  return {steps:p.num_steps,fixed:p.policy==="live_fixed",
    sample:{score:p.difficulty_score,steps:p.calibrated_steps,protection:p.protection,weights:p.style_weights}};
}

function cancelLive(){
  // A submitted job can finish on the server. Never apply it to a new selection.
  liveJob?.abort();
  liveJob=null;
  showLiveMask=false;
  $("#livePanel").hidden=true;
  $("#transfer").disabled=true;
}

function livePhase(phase,status){
  const busy=phase==="running";
  $("#livePanel").dataset.phase=phase;
  $("#liveStatus").textContent=status;
  $("#liveProgress").hidden=!busy;
  $("#transfer").disabled=busy||phase==="offline"||phase==="done";
  $("#transfer").hidden=phase==="done"||phase==="preview";
  $("#transfer span").textContent=busy?"迁移中":phase==="error"?"重试迁移":"开始迁移";
}

function livePanel(item){
  const s=item.settings;
  $("#livePanel").hidden=item.tested;
  if(item.tested)return;
  const p=item.live, notice=$("#liveNotice");
  $("#liveWeights").hidden=!p;
  $("#liveMask").hidden=!item.mask;
  const sliders=$("#liveSliders");
  if(sliders)sliders.hidden=!localService||s.strategy!=="auto";
  if(p){
    const seconds=Number.isFinite(p.elapsed_ms)?` · ${(p.elapsed_ms/1000).toFixed(1)} 秒`:"";
    livePhase("done","远程 GPU 迁移完成"+seconds);
    $("#liveWeights").textContent="参考画权重　"+p.style_weights.map(w=>(w*100).toFixed(1)+"%").join(" / ");
    const alphaTxt=Number.isFinite(p.ortho_style_alpha)?` · α ${p.ortho_style_alpha.toFixed(2)}`:"";
    const protTxt=Number.isFinite(p.protection_scale)?` · 保护 ${p.protection_scale.toFixed(1)}×`:"";
    notice.textContent=`反演与重绘各 ${p.ddim_per_direction} 步 · 重绘强度 ${p.sdedit_strength.toFixed(2)}${alphaTxt}${protTxt}`;
    $("#stepHint").textContent=`自动选 ${p.calibrated_steps} 步`;
    return;
  }
  if(!localService){
    livePhase("offline","本地配色预览 · 图片未发送");
    notice.textContent="如需模型迁移，请运行同级的「启动在线推理.cmd」，在打开的服务页重新上传图片。";
  }else if(s.strategy!=="auto"){
    livePhase("preview","本地配色预览 · 图片未发送");
    notice.textContent="滑块只调节浏览器预览。切换至「联合自适应」可使用远程 GPU 迁移。";
  }else{
    livePhase("ready","本地配色预览 · 图片未发送");
    const refs=s.style==="custom"?`和 ${s.refs.length} 幅自定义参考画`:"";
    notice.textContent=`点击「开始迁移」将把居中裁方的图片${refs}上传至配置的远程 GPU 处理。首次启动可能需要 3 分钟。`;
  }
}

function attachLiveMask(root,item){
  if(!item.mask)return;
  const active=showLiveMask&&state.mode==="pair";
  $("#stepHint").textContent=`自动选 ${item.live.calibrated_steps} 步`;
  const layer=document.createElement("canvas");
  layer.width=layer.height=96;
  layer.hidden=!active;
  layer.setAttribute("aria-hidden","true");
  if(root.id==="stage")layer.id="liveOverlay";
  $(".original",root).append(layer);
  if(active){
    paintMask(layer,item.mask);
    $(".label",root).textContent="青色越亮，保护越强";
  }
  $("#liveMask").setAttribute("aria-pressed",active);
  $("#liveMask").textContent=active?"隐藏保护区域":"显示保护区域";
}

// Polling only reads model state. Warmup is explicit and never carries artwork.
let serviceTimer, serviceVersion=0;
async function serviceState(warm=false){
  clearTimeout(serviceTimer);
  const ticket=++serviceVersion;
  const badge=$(".status"),button=$("#warmup");
  if(warm)button.disabled=true;
  const controller=new AbortController();
  const timeout=setTimeout(()=>controller.abort(),5500);
  const options={signal:controller.signal,cache:"no-store",mode:"same-origin",redirect:"error"};
  if(warm)Object.assign(options,{method:"POST",headers:{"X-SCFlow":"1","Content-Type":"application/json"},body:"{}"});
  let data;
  try {
    const res=await fetch(warm?"/api/warmup":"/api/status",options);
    data=await res.json();
    if(!res.ok||!["idle","starting","running","ready","error"].includes(data.state))
      throw new Error(data.error||"推理服务不可用");
  }catch{
    data={state:"error",message:"请检查本机服务或 SSH 连接，点击重试。"};
  }finally{
    clearTimeout(timeout);
  }
  if(ticket!==serviceVersion)return;
  const phase=data.state;
  badge.dataset.state=phase;
  button.textContent={idle:"预热模型",starting:"正在加载模型",ready:"GPU 已就绪",running:"GPU 迁移中",error:"重连 GPU"}[phase];
  button.disabled=phase!=="idle"&&phase!=="error";
  badge.title=phase==="idle"?"提前加载远程模型，不发送图片":data.message||data.stage;
  if(warm&&phase==="error")toast(badge.title);
  if(liveJob&&["starting","running"].includes(phase)&&data.stage)$("#liveStatus").textContent=data.stage;
  serviceTimer=setTimeout(()=>serviceState(),liveJob||phase==="starting"||phase==="running"?1400:25000);
}

function validateTransfer(data,s){
  const p=data.params;
  if(!/^data:image\/png;base64,[a-zA-Z0-9+/=]+$/.test(data.image)
    ||p?.model_inference!==true||p.precomputed!==false
    ||p.policy!==(s.fixed?"live_fixed":"live_adaptive")
    ||!budgets.includes(p.num_steps)||p.nfe!==p.num_steps||!budgets.includes(p.calibrated_steps)
    ||p.num_steps!==(s.fixed||p.calibrated_steps)||!Number.isFinite(p.difficulty_score)
    ||!Number.isFinite(p.protection)||!Number.isFinite(p.sdedit_strength)||!Number.isFinite(p.ddim_per_direction)
    ||(p.ortho_style_alpha!==undefined&&!Number.isFinite(p.ortho_style_alpha))
    ||(p.protection_scale!==undefined&&!Number.isFinite(p.protection_scale))
    ||!Array.isArray(p.style_weights)||p.style_weights.length!==s.refs.length||!p.style_weights.every(Number.isFinite)
    ||(data.mask&&!/^[a-zA-Z0-9+/]{12288}$/.test(data.mask)))
    throw new Error("返回的图片或模型参数不完整，请重试");
}

async function startTransfer(){
  const item=current;
  if(!localService||liveJob||!item||item.tested||$("#transfer").disabled)return;
  const s=item.settings;
  if(s.strategy!=="auto"||!userInput(s))return;
  const job=liveJob=new AbortController();
  const ticket=version;
  const stale=()=>job.signal.aborted||version!==ticket||current!==item;
  livePhase("running","正在准备图片");
  setPreviewBusy(true);
  try{
    // Custom uploads are already cropped PNGs. Built-in scenes can be JPEGs.
    const image=customPhotos.has(s.photo)?item.before:squarePNG(await imageOf(item.before));
    if(stale())return;
    const body={image,style:s.style,refs:s.style==="custom"?item.refs:s.refs,steps:s.fixed||0};
    const aEl=$("#liveAlpha"), pEl=$("#liveProtect");
    if(aEl)body.ortho_alpha=Number(aEl.value);
    if(pEl)body.protection_scale=Number(pEl.value);
    livePhase("running","正在提交到远程 GPU");
    const request=fetch("/api/transfer",{method:"POST",mode:"same-origin",redirect:"error",signal:job.signal,
      headers:{"X-SCFlow":"1","Content-Type":"application/json"},body:JSON.stringify(body)});
    serviceState();
    const res=await request;
    const data=await res.json();
    if(stale())return;
    if(!res.ok||data.error)throw new Error(data.error||"推理服务暂时不可用，请重试");
    validateTransfer(data,s);
    await imageOf(data.image);
    if(stale())return;
    const p=data.params;
    const aTag=Number.isFinite(p.ortho_style_alpha)&&Math.abs(p.ortho_style_alpha-0.5)>1e-3?`_a${Math.round(p.ortho_style_alpha*100)}`:"";
    const pTag=Number.isFinite(p.protection_scale)&&Math.abs(p.protection_scale-1.0)>1e-3?`_p${Math.round(p.protection_scale*100)}`:"";
    const id=`live_${s.photo}_${s.style}_${s.fixed?"fixed":"auto"}_${p.num_steps}${s.refs.length===3?"":"_r"+s.refs.length}${aTag}${pTag}`;
    current={...item,id,after:data.image,live:p,mask:data.mask};
    showCurrent();
    livePanel(current);
  }catch(error){
    if(stale())return;
    const connection=error instanceof TypeError||error instanceof SyntaxError;
    livePhase("error",connection?"无法连接推理服务，请检查启动窗口后重试":error.message);
    $("#liveNotice").textContent="当前仍是浏览器预览。点击重试会将本次裁方后的照片和所选自定义参考画再次提交至配置的远程 GPU。";
  }finally{
    if(job===liveJob){
      job.abort();
      liveJob=null;
      setPreviewBusy(false);
      serviceState();
    }
  }
}

function bindDrop(zone,accept){
  zone.addEventListener("dragover",e=>{
    if(!e.dataTransfer.types.includes("Files"))return;
    e.preventDefault();
    e.dataTransfer.dropEffect="copy";
    zone.classList.add("dropTarget");
  });
  zone.addEventListener("dragleave",e=>{
    if(!zone.contains(e.relatedTarget))zone.classList.remove("dropTarget");
  });
  zone.addEventListener("drop",e=>{
    e.preventDefault();
    zone.classList.remove("dropTarget");
    accept([...e.dataTransfer.files]);
  });
}

function initLive(){
  if(localService){
    $(".status").innerHTML='<b></b><button id="warmup" disabled>检查模型</button>';
    on("#warmup",()=>serviceState(true));
    serviceState();
    window.addEventListener("pageshow",event=>{if(event.persisted)serviceState();});
    $("#dropHint").hidden=false;
    on("#dropHint",()=>$("#files").click());
  }
  on("#transfer",startTransfer);
  const onSlider=()=>{
    const aEl=$("#liveAlpha"), pEl=$("#liveProtect");
    if(aEl)$("#liveAlphaVal").textContent=Number(aEl.value).toFixed(2);
    if(pEl)$("#liveProtectVal").textContent=`${Number(pEl.value).toFixed(1)}×`;
    if(current?.live&&!liveJob){
      $("#livePanel").dataset.phase="ready";
      $("#transfer").hidden=false;
      $("#transfer").disabled=false;
      $("#transfer span").textContent="按新参数重生成";
    }
  };
  const resetLiveSliders=()=>{
    const aEl=$("#liveAlpha"), pEl=$("#liveProtect");
    if(aEl)aEl.value="0.50";
    if(pEl)pEl.value="1.00";
    onSlider();
  };
  on("#liveAlpha",onSlider,"input");
  on("#liveProtect",onSlider,"input");
  on("#reset",resetLiveSliders);
  on("#liveMask",()=>{
    if(!current?.mask)return;
    showLiveMask=!showLiveMask;
    state.mode="pair";
    controls();
    showCurrent();
  });
  bindDrop($("#contents"),addPhotos);
  bindDrop($("#stage"),addPhotos);
}

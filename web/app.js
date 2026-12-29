"use strict";
const $ = (q, root=document) => root.querySelector(q);
const $$ = (q, root=document) => [...root.querySelectorAll(q)];
const icons = {
  route:"M4 12h3c5 0 5-7 10-7h4m-3-3 3 3-3 3M7 12c5 0 5 7 10 7h4m-3-3 3 3-3 3",
  studio:"M4 4h6v7H3V5a1 1 0 0 1 1-1ZM14 4h6a1 1 0 0 1 1 1v4h-7ZM3 15h7v5H4a1 1 0 0 1-1-1ZM14 13h7v6a1 1 0 0 1-1 1h-6Z",
  gallery:"M3 6v12a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2ZM3 17l5-5 4 4 4-6 5 7M9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0Z",
  chart:"M3 3v16a2 2 0 0 0 2 2h16M8 16v-5M13 16V4M18 16V8",
  book:"M12 6C9 4 6 4 2 4v14c4 0 7 0 10 2 3-2 6-2 10-2V4c-4 0-7 0-10 2v14",
  moon:"M21 14A9.5 9.5 0 0 1 10 3a9.5 9.5 0 1 0 11 11Z",
  sun:"M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0Z",
  image:"M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 17l4-4 4 4 5-7 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0Z",
  upload:"M12 16V3m-5 5 5-5 5 5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4",
  download:"M12 3v12m-5-5 5 5 5-5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4",
  palette:"M12 2a10 10 0 1 0 0 20c3 0 3.7-2 2.2-3.9-1.3-1.7-.4-3.1 1.6-3.1H18c3 0 4-1.8 4-4 0-5-5-9-10-9ZM7.5 12a.6.6 0 1 1-1.2 0 .6.6 0 1 1 1.2 0M10 7.6a.6.6 0 1 1-1.2 0 .6.6 0 1 1 1.2 0M15 7a.6.6 0 1 1-1.2 0 .6.6 0 1 1 1.2 0M18 10a.6.6 0 1 1-1.2 0 .6.6 0 1 1 1.2 0",
  plus:"M12 4v16M4 12h16",check:"m5 12 4 4L19 6",close:"M5 5l14 14M5 19 19 5",
  right:"m9 6 6 6-6 6",down:"m6 9 6 6 6-6",drag:"m8.5 7-5 5 5 5m7-10 5 5-5 5",
  tune:"M3 6h4m5 0h9M3 18h9m5 0h4M7 6a2.5 2.5 0 1 1 5 0 2.5 2.5 0 1 1-5 0M12 18a2.5 2.5 0 1 1 5 0 2.5 2.5 0 1 1-5 0",
  reset:"M3 4v6h6m-6 0a9 9 0 1 1 2 8",info:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 11v5m0-9v.4",
  spark:"M10 4c1.4 6.8 2.4 7.7 9 9-6.6 1.3-7.6 2.2-9 9-1.3-6.8-2.4-7.7-9-9 6.6-1.3 7.7-2.2 9-9ZM18 2v6m-3-3h6m-1 12v4m-2-2h4",
  split:"M12 2v20M8 5H4a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h4M16 5h4a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1h-4",
  pair:"M3 5h7v14H3ZM14 5h7v14h-7Z",
  expand:"M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  heart:"M12 21 3.7 12.5a5.6 5.6 0 0 1 8.3-7.6 5.6 5.6 0 0 1 8.3 7.6Z",
  file:"M6 2h8l5 5v15H5V2Zm7 0v6h6M9 12h6m-6 4h5",
  box:"m12 2 9 5v10l-9 5-9-5V7Zm0 20V12L3 7m9 5 9-5M7.5 4.5l9 5"
};
function icon(name) {
  return `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
}
$$("[data-i]").forEach(node=>{node.outerHTML=icon(node.dataset.i);});
const esc = str => String(str).replace(/[&<>"']/g, s=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[s]));
const on = (id, fn) => $(id).onclick=fn;
const modal=$("#modal");
let toastTimeout;
function toast(text) {
  const box=$("#toast");
  box.textContent=text;
  box.hidden=false;
  clearTimeout(toastTimeout);
  toastTimeout=setTimeout(()=>box.hidden=true,2900);
}
function show(title, html, size="") {
  modal.className=size;
  modal.innerHTML=`<div class="row heading"><h2 id="dialogTitle">${esc(title)}</h2><button class="square" id="close" aria-label="关闭">${icon("close")}</button></div>${html}`;
  on("#close",()=>modal.close());
  if (!modal.open) modal.showModal();
  modal.scrollTop=0;
}
modal.addEventListener("close",()=>{if(!modal.open) modal.replaceChildren();});
modal.addEventListener("click",e=>{
  if (e.target!==modal) return;
  const b=modal.getBoundingClientRect();
  if (e.clientX<b.left || e.clientX>b.right || e.clientY<b.top || e.clientY>b.bottom) modal.close();
});
function store(key, value) {
  try { localStorage.setItem("scflow."+key,JSON.stringify(value)); }
  catch { toast("当前浏览器只在本次打开期间保留设置"); }
}
function recall(key, fallback) {
  try { return JSON.parse(localStorage.getItem("scflow."+key)) ?? fallback; }
  catch { return fallback; }
}

const photoIds=["38","04","02","26","30","36"];
const styleIds=["Impressionism","Art_Nouveau","Cubism"];
const customPhotos=new Map();
const saved=new Set(recall("saved",[]).filter(id=>Object.hasOwn(DATA.grid,id)||Object.hasOwn(DATA.gallery,id)||flowSettings(id)));
const state={photo:"26",style:"Art_Nouveau",strategy:"auto",fixed:0,gate:FLOW.gate,refs:[0,1,2],redraw:5,alpha:6,mode:"pair",split:44};
let current, version=0, uploads=[], galleryStyle="Impressionism", onlySaved=false;
const photoName=id=>DATA.photos[id] || DATA.scenes[id] || customPhotos.get(id)?.name;
const assetSrc=id=>customPhotos.has(id) ? Promise.resolve(customPhotos.get(id).src) : media(id);
const refGroup=s=>s.style==="custom" ? uploads : DATA.refs[s.style];
const refSrc=ref=>ref.src || media(ref.key);
const styleName=s=>DATA.styles[s.style] || "自定义";
const refImages=s=>Promise.all(s.refs.map(i=>refSrc(refGroup(s)[i])));
function keyFor(s) { return `${s.photo}_${s.style}_r${s.redraw}_a${s.alpha}`; }
function gridSettings(id) {
  const [,photo,style,r,a]=id.match(/^(\d+)_(.+)_r(\d)_a(\d)$/);
  return {photo,style,strategy:"grid",redraw:+r,alpha:+a,refs:[0,1,2]};
}
function inGrid(s) {
  return s.strategy==="grid" && s.refs?.length===3 && Object.hasOwn(DATA.grid,keyFor(s));
}
const tick=`<b>${icon("check")}</b>`;
function tile(key,label,src) {
  return `<button class="tile" data-id="${key}" title="${esc(label)}"><img alt="" src="${src}"><span>${esc(label)}</span>${tick}</button>`;
}
async function makeTiles() {
  const pics=await Promise.all(photoIds.map(async id=>tile(id,photoName(id),await media(id))));
  $("#photos").innerHTML=pics.join("");
  const covers=[2,2,0];
  const styles=await Promise.all(styleIds.map(async (id,i)=>tile(id,DATA.styles[id],await refSrc(DATA.refs[id][covers[i]]))));
  $("#styles").innerHTML=styles.join("");
}
function setTheme(dark) {
  document.documentElement.classList.toggle("dark",dark);
  $("#theme").innerHTML=icon(dark?"sun":"moon");
  $("#theme").title=dark?"切换浅色模式":"切换深色模式";
  $("#theme").setAttribute("aria-label",$("#theme").title);
}
setTheme(recall("dark",false));
on("#theme",()=>{ const dark=!document.documentElement.classList.contains("dark");setTheme(dark);store("dark",dark); });

function picture(root, before, after, s, mode, split=44, live=null) {
  const auto=decision(s);
  const anchor=auto ? (s.photo==="26" ? .56 : .5) : (({38:.79,26:.34,30:.42,36:.61})[s.photo] ?? .5);
  root.innerHTML=`<div class="picture ${mode}" style="--anchor:${anchor}">
    <div class="photo result crop"><img alt="${esc(styleName(s))}风格结果" src="${after}"></div>
    <div class="photo original"><img alt="原始图像" src="${before}"></div>
    <span class="label">原图</span><span class="label after">${live?`GPU 迁移 · ${live.num_steps} 步`:auto?flowLabel(auto):inGrid(s)||s.gallery?"迁移结果":"本地预览"}</span>
    <div class="grab" role="slider" tabindex="0" aria-label="原图显示比例" aria-valuemin="0" aria-valuemax="100">
      <div class="division"><span>${icon("drag")}</span></div></div></div>`;
  const area=$(".grab",root);
  const change=value=>{
    split=Math.max(0,Math.min(100,Math.round(value)));
    if (root.id==="stage") state.split=split;
    area.parentElement.style.setProperty("--split",split+"%");
    area.setAttribute("aria-valuenow",split);
    area.setAttribute("aria-valuetext",split+"%");
    $(".label",root).style.visibility=split<14&&mode==="slide"?"hidden":"";
    $(".after",root).style.visibility=split>83&&mode==="slide"?"hidden":"";
  };
  change(split);
  const drag=e=>{
    const rect=area.getBoundingClientRect();
    change((e.clientX-rect.left)*100/rect.width);
  };
  area.onpointerdown=e=>{area.setPointerCapture(e.pointerId);drag(e);};
  area.onpointermove=e=>{if(area.hasPointerCapture(e.pointerId)) drag(e);};
  area.onkeydown=e=>{
    const next={ArrowLeft:split-2,ArrowRight:split+2,Home:0,End:100}[e.key];
    if (next!==undefined) {e.preventDefault();change(next);}
  };
}

const metrics={f1:"边缘 F1",ssim:"SSIM",dino:"DINOv2",lpips:"LPIPS"};
const levels=[3,4,5,6,7];
$("#stepper").innerHTML=stepButtons("step");
if(!JOINT)$('[data-strategy="auto"]').innerHTML=icon("route")+"历史二档";
function controls() {
  const flow=decision(state);
  const personal=userInput(state);
  const canSubmit=personal&&state.strategy==="auto"&&localService;
  $("#stepControls").hidden=(!flow||flow.legacy)&&!canSubmit;
  $("#legacyNote").hidden=!flow?.legacy;
  $("#gridControls").hidden=!!flow||state.strategy==="auto";
  $("#clearRefs").hidden=!uploads.length;
  $("#batch").innerHTML=icon("spark")+(personal?"批量预览":"批量创作");
  if(!$("#stepControls").hidden){
    $("#stepHint").textContent=flow?.fixed?`自动选 ${flow.sample.steps} 步`:canSubmit?(state.fixed?"手动固定":"运行时自动选择"):"按图像难度分配";
    $$("[data-step]").forEach(el=>el.setAttribute("aria-pressed",Number(el.dataset.step)===state.fixed));
  }
  $$("[data-strategy]").forEach(el=>el.setAttribute("aria-pressed",el.dataset.strategy===state.strategy));
  $(".workspace").classList.toggle("noDecision",inGrid(state));
  for (const id of ["redraw","alpha"]) {
    const range=$("#"+id);
    range.value=state[id];
    range.style.setProperty("--pos",100*(range.value-range.min)/(range.max-range.min)+"%");
    const shown=(state[id]/10).toFixed(1);
    $(`output[for=${id}]`).value=shown;
    range.setAttribute("aria-valuetext",shown);
  }
  $$("#contents .tile").forEach(el=>el.setAttribute("aria-pressed",el.dataset.id===state.photo));
  $$("#styles .tile").forEach(el=>el.setAttribute("aria-pressed",el.dataset.id===state.style));
  $$("[data-mode]").forEach(el=>el.setAttribute("aria-pressed",el.dataset.mode===state.mode));
}
function showLike(btn,id) {
  const liked=saved.has(id);
  btn.setAttribute("aria-pressed",liked);
  btn.classList.toggle("liked",liked);
  btn.title=liked?"取消收藏":"收藏作品";
  btn.setAttribute("aria-label",btn.title);
}
function showTileBudgets(s,flow) {
  // Display the measured route of each possible next click, never a manual override.
  const auto=flow&&!flow.legacy&&!flow.fixed;
  for(const tile of $$("#photos .tile,#styles .tile")){
    const isStyle=!!tile.closest("#styles");
    const key=isStyle?"campus_"+s.photo+"_"+tile.dataset.id:"campus_"+tile.dataset.id+"_"+s.style;
    const route=auto&&JOINT.cases[key];
    const label=$("span",tile).textContent;
    if(route)tile.dataset.autoBudget=String(route.steps);
    else delete tile.dataset.autoBudget;
    tile.title=route?label+" · 自动 "+route.steps+" 步 · 难度 "+route.score.toFixed(3):label;
    tile.setAttribute("aria-label",tile.title);
  }
}
function favorite(id) {
  if (saved.has(id)) saved.delete(id); else saved.add(id);
  store("saved",[...saved]);
  toast(saved.has(id)?"已加入校园画廊的「我的收藏」":"已取消收藏");
  if (current) showLike($("#like"),current.savedId);
}
async function renderOutput(s) {
  const before=await assetSrc(s.photo);
  const refs=await refImages(s);
  const flow=decision(s);
  const tested=!!flow||inGrid(s);
  const id=flow?flow.image:tested?keyFor(s):`local_${s.photo}_${s.style}_r${s.redraw}_a${s.alpha}`;
  const after=tested?await media(id):await palettePreview(before,refs,s.redraw,s.alpha);
  return {before,after,id,refs,tested,settings:s,flow,savedId:flow?.savedId||id};
}
function showCurrent() {
  if (!current) return;
  const {settings:s,before,after,id,refs,tested}=current;
  const stack=refs.map(src=>`<img src="${src}" alt="">`).join("");
  const description=tested?"三图加权融合":(refs.length===1?"单图参考":refs.length+" 张参考图");
  $("#refs").innerHTML=`<span class="stack">${stack}</span>${description}<small>查看参考</small>${icon("right")}`;
  const engine=current.flow?(current.flow.legacy?"历史二档":current.flow.fixed?"手动固定":"联合模型"):"结构引导";
  $("#engine").textContent=current.live?"远程 GPU · 实时迁移":tested?engine+" · 预生成":"本地预览";
  $("#name").innerHTML=`<strong>${esc(photoName(s.photo))}</strong><div class="vr"></div><span>${styleName(s)}</span>`;
  const seed=current.live?current.live.seed:current.flow&&!current.flow.legacy?JOINT.model.seed:2025;
  $("#meta").innerHTML=tested||current.live?`512 × 512 <span class="desktop">px · PNG${Number.isFinite(seed)?" · Seed "+seed:""}</span><span class="mobile">· ${current.live?"GPU 迁移":"SCFlow 预生成"}</span>`:"512 × 512 px · 本地预览";
  $("#like").hidden=!tested;
  showLike($("#like"),current.savedId);
  picture($("#stage"),before,after,s,state.mode,state.split,current.live);
  attachLiveMask($("#stage"),current);
  showDecision(current);
  const extra=$("#photos .extra");
  if (!photoIds.includes(s.photo)&&FLOW.photos.includes(s.photo)) {
    if(extra?.dataset.id!==s.photo){
      extra?.remove();
      $("#photos").insertAdjacentHTML("beforeend",tile(s.photo,photoName(s.photo),before));
      $("#photos .tile:last-child").classList.add("extra");
      $("#photos .extra").setAttribute("aria-pressed","true");
    }
  } else extra?.remove();
  showTileBudgets(s,current.flow);
}
function setPreviewBusy(busy){
  $(".foot").classList.toggle("busy",busy);
  $$(".foot button, #expand").forEach(btn=>btn.disabled=busy);
}
async function refresh() {
  cancelLive();
  if(state.strategy==="legacy"&&!decision(state))state.strategy="auto";
  const ticket=++version, settings={...state};
  controls();
  setPreviewBusy(true);
  try {
    const result=await renderOutput(settings);
    await imageOf(result.after);
    if (ticket!==version) return;
    current=result;
    showCurrent();
    livePanel(current);
    setPreviewBusy(false);
  } catch (error) {
    if (ticket!==version) return;
    current=null;
    $("#stage").innerHTML='<p class="notice">图片加载失败，请确认工作台资源完整后重试。</p>';
    $("#decision").replaceChildren();
    toast(error.message);
  }
}
function chooseGrid(id) {
  modal.close();
  Object.assign(state,flowSettings(id)||gridSettings(id));
  location.hash="studio";
  refresh();
}
on("#contents",e=>{
  const item=e.target.closest(".tile");
  if (item&&item.dataset.id!==state.photo) {state.photo=item.dataset.id;refresh();}
});
on("#styles",e=>{
  const item=e.target.closest(".tile");
  if (item&&(item.dataset.id!==state.style||state.refs.length!==3)) {state.style=item.dataset.id;state.refs=[0,1,2];refresh();}
});
on("#views",e=>{
  const btn=e.target.closest("[data-mode]");
  if (btn) {state.mode=btn.dataset.mode;showLiveMask=false;controls();showCurrent();}
});
for (const name of ["alpha","redraw"]) $("#"+name).oninput=e=>{state[name]=+e.target.value;refresh();};
on("#reset",()=>{
  if(state.strategy!=="grid") Object.assign(state,{strategy:"auto",fixed:0,gate:FLOW.gate});
  else {state.redraw=5;state.alpha=6;}
  refresh();
});
on("#strategy",e=>{
  const strategy=e.target.closest("[data-strategy]")?.dataset.strategy;
  if(!strategy||strategy===state.strategy)return;
  if(strategy==="auto"){
    state.fixed=0;
    state.gate=FLOW.gate;
  }else if(!photoIds.includes(state.photo)&&!userInput(state)){
    toast("该照片没有结构调参实验，已切换到银杏大道");
    state.photo="38";
  }
  state.strategy=strategy;
  refresh();
});
on("#stepper",e=>{
  const button=e.target.closest("[data-step]");
  if(button&&Number(button.dataset.step)!==state.fixed){state.fixed=Number(button.dataset.step);refresh();}
});
on("#like",()=>favorite(current.savedId));
on("#jump",()=>$(".workspace").scrollIntoView({block:"start"}));
on("#expand",()=>{
  show(`${photoName(state.photo)} · ${styleName(state)}`,'<div class="stage" id="big"></div>',"full");
  picture($("#big"),current.before,current.after,state,state.mode,state.split,current.live);
  attachLiveMask($("#big"),current);
});
on("#upload",()=>$("#files").click());
$("#files").onchange=e=>{
  const files=[...e.target.files];
  e.target.value="";
  addPhotos(files);
};
async function addPhotos(files){
  if (!files.length) return;
  if (files.length+customPhotos.size>12) return toast("最多可添加 12 张图片，请先移除已上传的图片");
  try {
    const added=[];
    for (const file of files) added.push(await readPhoto(file));
    const first="upload"+customPhotos.size;
    added.forEach(img=>customPhotos.set("upload"+customPhotos.size,img));
    state.photo=first;
    state.strategy=localService?"auto":"grid";
    state.fixed=0;
    const list=$("#customPhotos");
    list.hidden=false;
    list.innerHTML=[...customPhotos].map(([id,img])=>tile(id,img.name,img.src)).join("")+
      '<button class="link" id="removePhotos">移除上传图片</button>';
    on("#removePhotos",()=>{
      if(customPhotos.has(state.photo)) state.photo="26";
      customPhotos.clear();list.replaceChildren();list.hidden=true;refresh();
    });
    refresh();
  } catch (error) { toast(error.message); }
}
// Reference picker

function referencePicker(custom=false) {
  let selected=custom ? [] : [...state.refs];
  let group=custom ? [] : refGroup(state);
  let local=custom || state.style==="custom";
  show("风格参考",`<p class="text">选择 1 至 3 张画作，或拖入自定义参考画。校园样片搭配三幅内置画作时可直接查看预生成结果。其他组合先在浏览器内预览。${localService?"点击「开始迁移」后才会提交至配置的远程 GPU。":""}</p>
    <div class="tiles" id="refList"></div>
    <p class="text" id="refNote"></p>
    <input type="file" accept="image/png,image/jpeg,image/webp" multiple id="refInput" hidden>
    <div class="row actionbar"><button id="addRef" class="outline">${icon("upload")}上传参考画</button>
    <button class="primary" id="applyRefs">应用参考</button></div>`);
  const sync=()=>{
    const same=current?.live&&group===refGroup(state)&&selected.join()===state.refs.join();
    const weights=same?current.live.style_weights:!local&&selected.length===3?decision({...state,refs:selected})?.sample?.weights:null;
    $$("#refList button").forEach((btn,i)=>{
      btn.setAttribute("aria-pressed",selected.includes(i));
      const badge=$("small",btn);
      const weight=weights?.[selected.indexOf(i)];
      badge.hidden=weight==null;
      if(weight!=null){
        badge.dataset.weight=weight;
        badge.textContent=`融合权重 ${(100*weight).toFixed(1)}%`;
      }else delete badge.dataset.weight;
    });
    $("#applyRefs").disabled=!selected.length;
    $("#refNote").textContent=group.length?`已选 ${selected.length} 张 · ${local?"自定义图片":styleName(state)+" / WikiArt"}`:"支持 JPG、PNG、WebP，每张不超过 20 MB。";
  };
  async function draw() {
    const cards=await Promise.all(group.map(async (ref,i)=>`<button class="choice" data-ref="${i}"><img alt="" src="${await refSrc(ref)}"><span>${esc(ref.artist||ref.name)}</span><small hidden></small>${tick}</button>`));
    if (!$("#refList")) return;
    $("#refList").innerHTML=cards.join("");sync();
  }
  on("#refList",e=>{
    const btn=e.target.closest("[data-ref]");
    if (!btn) return;
    const i=+btn.dataset.ref;
    selected=selected.includes(i)?selected.filter(x=>x!==i):[...selected,i].sort();
    sync();
  });
  on("#addRef",()=>$("#refInput").click());
  $("#refInput").onchange=e=>{
    const files=[...e.target.files];
    e.target.value="";
    addReferences(files);
  };
  async function addReferences(files){
    if (!files.length) return;
    if (files.length>3) {$("#refNote").textContent="一次最多选择 3 幅参考画";return;}
    const input=$("#refInput");
    $("#applyRefs").disabled=true;
    try {
      const added=await Promise.all(files.map(readPhoto));
      if($("#refInput")!==input)return;
      local=true;group=added;selected=added.map((_,i)=>i);draw();
    } catch(error) { if($("#refInput")===input){sync();$("#refNote").textContent=error.message;} }
  }
  bindDrop($("#refList"),addReferences);
  on("#applyRefs",()=>{
    if(group===refGroup(state)&&selected.join()===state.refs.join()){modal.close();return;}
    if(local) {uploads=group;state.style="custom";}
    state.refs=selected;
    if(userInput(state))state.strategy=localService?"auto":"grid";
    modal.close();refresh();
  });
  draw();
}
on("#refs",()=>referencePicker());
on("#customRef",()=>referencePicker(true));
on("#clearRefs",()=>{
  uploads=[];
  if(state.style==="custom"){state.style="Art_Nouveau";state.refs=[0,1,2];refresh();}
  else $("#clearRefs").hidden=true;
});

function record(item) {
  const {settings:s,id,tested}=item;
  const shared={id,photo:photoName(s.photo),style:styleName(s),image_size:512,
    references:s.refs.map(i=>{const ref=refGroup(s)[i];return ref.file||ref.name;})};
  if(item.live)return {...item.live,...shared};
  if(item.flow) return {...shared,...flowRecord(s,item.flow)};
  if(!tested) return {...shared, source:"browser_palette_preview",model_inference:false,
    redraw:s.redraw/10,style_strength:s.alpha/10};
  return {...shared,source:"SCFlow-结构与画风实验",precomputed:true,...DATA.model,
    sdedit_strength:s.redraw/10,ortho_style_alpha:s.alpha/10,
    ddim_per_direction:DATA.grid[id].steps,metrics:DATA.grid[id]};
}
function saveBundle(items) {
  const entries=items.map(item=>[item.id+".png",pngBytes(item.after)]);
  const metadata=JSON.stringify(items.map(record),null,2);
  entries.push(["parameters.json",new TextEncoder().encode(metadata)]);
  saveFile(items.length===1?items[0].id+".zip":"SCFlow-系列作品.zip",zipFiles(entries));
}
on("#download",()=>saveFile(current.id+".png",current.after));
function menu(open) {
  $("#exportMenu").hidden=!open;
  $("#more").setAttribute("aria-expanded",open);
}
on("#more",()=>menu($("#exportMenu").hidden));
document.addEventListener("keydown",e=>{if(e.key==="Escape")menu(false);});
document.addEventListener("click",e=>{if(!e.target.closest("#more"))menu(false);});
on("#exportMenu",async e=>{
  const mode=e.target.closest("[data-save]")?.dataset.save;
  const item=current;
  if(mode==="json") saveFile(item.id+".json",jsonFile(record(item)));
  if(mode==="pair") saveFile(item.id+"_对比.png",await sideBySide(item.before,item.after));
  if(mode==="zip") saveBundle([item]);
});

on("#batch",async ()=>{
  const flow=decision(state);
  const ids=flow?FLOW.photos:[...photoIds,...customPhotos.keys()];
  const settings={...state};
  const selected=new Set(ids);
  const items=await Promise.all(ids.map(async id=>`<button class="choice" aria-pressed="true" data-photo="${id}"><img src="${await assetSrc(id)}" alt=""><span>${esc(photoName(id))}</span>${tick}</button>`));
  const subtitle=flow?(flow.legacy?"历史二档":flow.fixed?flowLabel(flow):"联合自适应 · 逐图选步"):userInput(settings)?"批量使用本地预览或预生成图，不会提交到 GPU":`重绘 ${settings.redraw/10} · 风格 ${settings.alpha/10}`;
  show("批量创作",`<p class="text">${styleName(settings)} · ${subtitle}。导出包包含每张作品的 PNG 和参数记录。</p>
    <button class="link" id="selectAll">取消全选</button>
    <div id="batchList" class="tiles">${items.join("")}</div>
    <div class="row actionbar"><p id="batchStatus"></p><button class="primary" id="batchRun">${icon("box")}导出 ZIP</button></div>`);
  const sync=()=>{
    $$("#batchList button").forEach(btn=>btn.setAttribute("aria-pressed",selected.has(btn.dataset.photo)));
    if(flow){
      const counts=[0,0,0,0];
      for(const photo of selected)counts[decision({...settings,photo}).steps-1]++;
      $("#batchStatus").textContent=(flow.legacy?[1,4]:budgets).map(n=>`${n} 步 ${counts[n-1]} 张`).join(" · ");
    }else{
      const real=[...selected].filter(photo=>inGrid({...settings,photo})).length;
      $("#batchStatus").textContent=`SCFlow 预生成 ${real} 张 · 本地预览 ${selected.size-real} 张`;
    }
    $("#batchRun").disabled=!selected.size;
    $("#selectAll").textContent=selected.size===ids.length?"取消全选":"全选";
  };
  on("#selectAll",()=>{
    if(selected.size===ids.length)selected.clear();else ids.forEach(id=>selected.add(id));
    sync();
  });
  on("#batchList",e=>{
    const id=e.target.closest("[data-photo]")?.dataset.photo;
    if(!id)return;
    if(selected.has(id)) selected.delete(id);else selected.add(id);
    sync();
  });
  on("#batchRun",async e=>{
    const button=e.currentTarget;
    $$("#batchList button,#batchRun,#selectAll").forEach(btn=>btn.disabled=true);
    const bundle=[];
    try {
      for(const photo of selected) {
        if (!modal.open||!button.isConnected) return;
        $("#batchStatus").textContent=`正在处理 ${bundle.length+1} / ${selected.size}`;
        const result=await renderOutput({...settings,photo});
        if (!modal.open||!button.isConnected) return;
        bundle.push(result);
        $(`[data-photo="${photo}"] img`,modal).src=result.after;
        await new Promise(resolve=>setTimeout(resolve,0));
      }
      if (!modal.open||!button.isConnected) return;
      saveBundle(bundle);
      $("#batchStatus").textContent=`已打包 ${bundle.length} 张作品和参数记录`;
    } catch(error) {
      if(button.isConnected) $("#batchStatus").textContent=error.message;
    } finally {
      if(button.isConnected) $$("#batchList button,#batchRun,#selectAll").forEach(btn=>btn.disabled=false);
    }
  });
  sync();
});

document.addEventListener("click",e=>{
  const id=e.target.closest("[data-help]")?.dataset.help;
  if(!id)return;
  if(id==="redraw" || id==="alpha"){
    const redraw=id==="redraw";
    show(redraw?"重绘强度":"风格强度",`<p class="text">${redraw?
      "SCFlow 的重绘强度控制原图被重新绘制的程度。0.3 至 0.7 分别对应 8、10、12、15、18 步 DDIM 反演和重绘。数值较小时，建筑轮廓通常保留得更多。":
      "这里调节正交风格残差系数 α，范围从 0 到 0.8。提高它会增强与内容特征正交的风格分量。设为 0 时仍会使用参考画。"}</p>
      <p class="fine">本地预览中，两个滑块分别控制平滑范围和参考色的混合比例。</p>`);
  } else if(id==="steps") explainSteps();
});
on("#guide",()=>show("使用指南",`<div class="text">
  <h3>01　挑选照片与画派</h3><p>选择一张校园样片，切换印象派、新艺术或立体主义。点「查看参考」可查看本次融合的三幅 WikiArt 画作。</p>
  <h3>02　对照原图与结果</h3><p>默认并排展示完整方图，点击全屏图标查看细节。切换「滑动对比」可拖动分隔线或按左右方向键，这个视图会裁切画面以铺满窗口。</p>
  <h3>03　探索参数</h3><p>${JOINT?"联合自适应按照片与画风的难度选择 1 到 4 步。点数字可对照同一输入的固定步数结果，点「自动」或重置恢复实验策略。进入「自适应选步」页，可查看三项难度、历史二档，以及同一步数下关闭轮廓保护的结果。":"当前归档是历史二档版，进入「自适应选步」可比较 1 步和 4 步结果。"}「结构调参」使用另一组独立的重绘与风格强度实验。</p>
  <h3>04　导出系列作品</h3><p>「批量创作」可以对多张内容图应用相同配置。下载按钮旁的箭头提供对比图、参数 JSON 与打包下载。点击爱心可在校园画廊查看收藏。</p>
  <h3>自定义图片</h3><p>拖入 JPG、PNG 或 WebP，或点「上传图片」。选择内置画派或 1 至 3 幅参考画，先查看浏览器配色预览。${localService?"":"如需使用模型，请运行同级的「启动在线推理.cmd」，在打开的服务页重新选择图片。"}只有点击「开始迁移」时，当前照片和所选自定义参考画才会居中裁方后提交至配置的远程 GPU。首次启动可能需要 3 分钟。修改输入会停止接收旧结果，已提交的任务可能继续运行。请在移除图片或关闭页面前下载作品。</p>
  <h3>关于项目</h3><p>中南大学 · 图像处理与计算机视觉课程设计<br>基于流匹配的图像风格迁移生成系统 · SCFlow</p>
</div>`));

// Gallery and analysis

const allStyles=Object.keys(DATA.styles);
const galleryId=(photo,style)=>`csu_${photo}_${style.toLowerCase()}`;
const campusImage=id=>`campus/${id}.png`;
const gallerySettings=id=>({photo:id.slice(4,6),style:allStyles.find(s=>id.slice(7)===s.toLowerCase()),gallery:true});
function galleryDetails(id) {
  const s=gallerySettings(id), scores=DATA.gallery[id];
  const before=`campus/${s.photo}.jpg`, after=campusImage(id);
  const gridID=keyFor({...s,redraw:6,alpha:4});
  const adjustable=Object.hasOwn(DATA.grid,gridID);
  show(DATA.scenes[s.photo],`<div class="stage galleryStage"></div>
    <div class="text">${styleName(s)} · 重绘 0.6 · 风格 0.4 · SCFlow 预生成
    <p class="fine">DINOv2　${scores.dino.toFixed(3)}　　 LPIPS　${scores.lpips.toFixed(3)}</p></div>
    <div class="row actionbar">${adjustable?'<button class="outline" id="toStudio">在创作台调参</button>':""}
      <a class="primary" download="${id}.png" href="${after}">${icon("download")}下载图片</a></div>`);
  picture($(".galleryStage"),before,after,s,"slide");
  if(adjustable)on("#toStudio",()=>chooseGrid(gridID));
}
function gallery() {
  const ids=onlySaved ? [...saved].reverse() : Object.keys(DATA.scenes).sort().map(p=>galleryId(p,galleryStyle));
  const tabs=allStyles.map(s=>`<button data-style="${s}" aria-pressed="${galleryStyle===s}">${DATA.styles[s]}</button>`).join("");
  const cards=ids.map(id=>{
    const grid=Object.hasOwn(DATA.grid,id);
    const flow=flowSettings(id);
    const s=flow||(grid?gridSettings(id):gallerySettings(id));
    const src=flow?`data-media="${decision(flow).image}"`:grid?`data-media="${id}"`:`src="${campusImage(id)}"`;
    const title=grid||flow?photoName(s.photo):DATA.scenes[s.photo];
    return `<article class="card shot" data-id="${id}">
      <button data-open="${id}"><span class="thumb"><img loading="lazy" ${src} alt=""></span>
        <span class="legend" title="${esc(title)}">${esc(title)}<small>${styleName(s)} · ${flow?flowLabel(decision(flow)):grid?`重绘 ${s.redraw/10} / 风格 ${s.alpha/10}`:"校园 "+s.photo}</small></span></button>
      <button class="square" data-fav="${id}">${icon("heart")}</button>
    </article>`;
  });
  $("#gallery").innerHTML=`<div class="title"><div><h1>校园画廊</h1><p>中南大学 30 景 · 8 种画派 · 240 张 SCFlow 作品</p></div>
    <div class="segments"><button data-saved="no" aria-pressed="${!onlySaved}">全部作品</button>
    <button data-saved="yes" aria-pressed="${onlySaved}">${icon("heart")}我的收藏 (${saved.size})</button></div></div>
    ${onlySaved?"":`<div class="filters">${tabs}</div>`}
    <div class="wall">${cards.join("")||'<div class="card empty"><h2 style="justify-content:center">还没有收藏</h2><p>点击作品旁的爱心，即可在这里再次打开。</p><button class="primary" data-saved="no">浏览校园画廊</button></div>'}</div>`;
  $$("#gallery [data-fav]").forEach(btn=>showLike(btn,btn.dataset.fav));
  loadThumbnails($("#gallery"));
}
const observer=new IntersectionObserver(entries=>{
  entries.forEach(({target,isIntersecting})=>{
    if(!isIntersecting) return;
    observer.unobserve(target);
    media(target.dataset.media).then(src=>target.src=src).catch(e=>toast(e.message));
  });
},{rootMargin:"200px"});
function loadThumbnails(root) {
  observer.disconnect();
  $$("[data-media]",root).forEach(img=>observer.observe(img));
}
on("#gallery",e=>{
  const btn=e.target.closest("button");
  if(!btn)return;
  const {style,saved,fav,open}=btn.dataset;
  if(open) return Object.hasOwn(DATA.gallery,open)?galleryDetails(open):chooseGrid(open);
  if(style)galleryStyle=style;
  if(saved)onlySaved=saved==="yes";
  if(fav)favorite(fav);
  gallery();
});

const methods={D:"单参考 1 步",E:"单参考 4 步",A2:"随机 SDEdit",A3:"DDIM 反演",A4:"正交残差",LOO:"去掉正交残差",A5:"完整方案"};
const fields=[
  ["artfid","ArtFID ↓",3],["style_fid","Style FID ↓",3],["lpips_alex","LPIPS ↓",4],
  ["dinov2_vits14_cosine","DINOv2 ↑",4],["style_top1_accuracy","Top-1 ↑",2]
];
let analysisTab=JOINT?.report?"joint":"matrix", study={subset:"holdout",photo:"38",style:"Impressionism",metric:"f1",sample:"Art_Nouveau"};
function dropdown(label, key, items, title) {
  return `<select aria-label="${label}" data-field="${key}">${items.map(id=>`<option value="${id}" ${id===study[key]?"selected":""}>${title(id)}</option>`).join("")}</select>`;
}
function matrix() {
  const cells=levels.flatMap(redraw=>[0,2,4,6,8].map(alpha=>{
    const id=keyFor({...study,redraw,alpha});
    const selected=id===keyFor(state)&&inGrid(state);
    return `<button class="choice" data-grid="${id}" aria-pressed="${selected}"><img data-media="${id}" alt="">
      <span>重绘 ${redraw/10} · α ${(alpha/10).toFixed(1)}</span><small>${metrics[study.metric]}　${DATA.grid[id][study.metric].toFixed(3)}</small>${tick}</button>`;
  }));
  return `<article class="card analytics"><div class="row"><h2>${icon("tune")}参数矩阵</h2>
    ${dropdown("选择场景","photo",photoIds,photoName)}
    ${dropdown("选择画派","style",styleIds,s=>DATA.styles[s])}
    ${dropdown("选择指标","metric",Object.keys(metrics),s=>metrics[s])}</div>
    <p>从上到下增加重绘强度，从左到右增加风格残差系数 α。<span class="mobile">横向滑动查看完整矩阵。</span>选择任意一张结果回到创作台查看原图对比。</p>
    <div class="mosaic">${cells.join("")}</div>
    <p>数据来自校园结构与画风实验，每格为当前照片及参考画的实测结果。固定随机种子 2025，采用两步中点法与 DDIM 反演。</p></article>`;
}
function benchmark() {
  const data=DATA.benchmark;
  const comparisons=Object.keys(methods);
  const best=fields.map(([key,label])=> (label.endsWith("↑")?Math.max:Math.min)(...Object.values(data).map(row=>row[key])));
  const rows=comparisons.map(name=>{
    const row=data[name];
    const cells=fields.map(([key,,digits],i)=>{
      const value=key==="style_top1_accuracy"?(row[key]*100).toFixed(digits)+"%":row[key].toFixed(digits);
      return `<td class="${row[key]===best[i]?"best":""}">${value}</td>`;
    });
    return `<tr><td>${name} · ${methods[name]}</td><td>${row.refs}</td><td>${row.nfe}</td>${cells.join("")}</tr>`;
  });
  const pictures=["原图",...comparisons].map(name=>{
    const path=name==="原图"?"content.jpg":name+"_"+study.sample+".png";
    return `<button class="choice" data-big="${name}"><img src="samples/${path}" alt="">${name}</button>`;
  });
  return `<article class="card analytics"><div class="row"><h2>${icon("pair")}同一张照片的七种方案</h2>
    ${dropdown("对照画派","sample",allStyles,s=>DATA.styles[s])}</div>
    <p>COCO × WikiArt · 各方案使用相同的内容图，点击放大单张结果。</p>
    <div class="bench">${pictures.join("")}</div></article>
    <article class="card analytics"><div class="row"><h2>${icon("chart")}基准实验与消融</h2><span class="tag">每组 800 对</span></div>
    <p>每组 100 张 COCO 照片与 8 个 WikiArt 画派配对。箭头表示指标的优选方向，蓝色标出每列最优值。NFE 为速度网络调用次数。</p>
    <div class="scroll"><table><thead><tr><th>方案</th><th>参考数</th><th>NFE</th>${fields.map(([,label])=>`<th>${label}</th>`).join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table></div>
    <p>A5 的 ArtFID 最低。去掉正交残差后，LPIPS 和 DINOv2 显示内容保留更好。单参考与三参考方案还改变了推理设置，不能将差异单独归因于参考数量。</p>
    <p>数据来源为 107 服务器主实验与历史 D、E 基线。校园组单独展示，不计入此表。</p></article>`;
}
function jointStudy(){
  const data=JOINT.report[study.subset];
  const names={joint:"联合自适应",plain:"关闭轮廓保护",fixed1:"固定 1 步",fixed2:"固定 2 步",
    fixed3:"固定 3 步",fixed4:"固定 4 步",random:"等预算随机分配 · 期望",old_adaptive:"历史二档"};
  const columns=[["steps","平均调用次数",2],["f1","轮廓 F1 ↑"],["ssim","SSIM ↑"],
                 ["dino","DINOv2 ↑"],["lpips","LPIPS ↓"],["hit8","画派命中率 ↑"]];
  const rows=Object.entries(names).map(([arm,name])=>{
    const values=columns.map(([key,,digits])=>`<td>${key==="hit8"?(100*data[arm][key]).toFixed(1)+"%":data[arm][key].toFixed(digits??4)}</td>`);
    return `<tr data-arm-result="${arm}"><td>${name}</td>${values.join("")}</tr>`;
  });
  const holdout=study.subset==="holdout";
  const n=holdout?54:72;
  const calls=Math.round(n*data.joint.steps);
  return `<article class="card analytics jointStudy">
    <div class="row"><h2>${icon("route")}选步与保真对照</h2>
     ${dropdown("实验范围","subset",["holdout","all"],s=>s==="holdout"?"留出集":"全部照片")}</div>
    <p>${n/3} 张照片 × 3 个画派，共 ${n} 组。${holdout?"这些照片未参与分界值校准。":"其中 6 张照片用于分界值校准。"}联合方案调用速度网络 ${calls} 次，比固定 4 步少 ${4*n-calls} 次。解码另计。</p>
    <div class="scroll"><table><thead><tr><th>方案</th>${columns.map(([,label])=>`<th>${label}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody></table></div>
    <p>轮廓 F1、SSIM 衡量边缘与结构的一致性。DINOv2 越高、LPIPS 越低，通常说明内容与原照越接近。画派命中率统计在八个画派中检索到目标画派的比例。</p>
    <p>关闭轮廓保护时，选步、重绘强度与参考画保持一致。随机分配保持四档频数不变，表内为所有排列的平均值。历史二档还更换了解码设置。</p>
    <a class="link" href="#adaptive">查看逐图对比 ${icon("right")}</a></article>`;
}
function analysis() {
  $("#analysis").innerHTML=`<div class="title"><div><h1>实验分析</h1><p>对比风格迁移中的内容保留与画风变化</p></div>
    <div class="segments">${JOINT?.report?`<button data-tab="joint" aria-pressed="${analysisTab==="joint"}">联合实验</button>`:""}
    <button data-tab="matrix" aria-pressed="${analysisTab==="matrix"}">校园参数实验</button>
    <button data-tab="benchmark" aria-pressed="${analysisTab==="benchmark"}">模型对比</button></div></div>
    ${analysisTab==="joint"?jointStudy():analysisTab==="matrix"?matrix():benchmark()}`;
  loadThumbnails($("#analysis"));
}
$("#analysis").onchange=e=>{study[e.target.dataset.field]=e.target.value;analysis();};
on("#analysis",e=>{
  const btn=e.target.closest("button");
  if(!btn)return;
  const {tab,grid,big}=btn.dataset;
  if(tab){analysisTab=tab;analysis();}
  if(grid)chooseGrid(grid);
  if(big)show(big==="原图"?big:big+" · "+methods[big],`<img class="enlarge" alt="${big}" src="${$("img",btn).src}">`);
});
function navigate() {
  const id=["studio","adaptive","gallery","analysis"].find(s=>"#"+s===location.hash)||"studio";
  $$("main>section").forEach(el=>el.hidden=el.id!==id);
  $$("nav a").forEach(a=>{
    if (a.hash==="#"+id) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  if(modal.open) modal.close();
  if(id==="adaptive")adaptivePage();
  if(id==="gallery")gallery();
  if(id==="analysis"){
    if(inGrid(state)) {study.photo=state.photo; study.style=state.style;}
    analysis();
  }
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",navigate);
initLive();
navigate();
makeTiles().then(refresh).catch(e=>toast(e.message));

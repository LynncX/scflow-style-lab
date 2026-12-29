"use strict";
const FLOW=DATA.adaptive;
const JOINT=DATA.joint;
const budgets=[1,2,3,4];

// The offline copy displays recorded outputs. Choosing a fixed budget only changes
// which image we read. Keep the measured route and its inputs in every export.
function decision(s) {
  if(!["auto","legacy"].includes(s.strategy) || s.refs?.length!==3) return null;
  const key=`campus_${s.photo}_${s.style}`;
  if(JOINT && s.strategy==="auto") {
    const sample=JOINT.cases[key];
    if(!sample)return null;
    const fixed=budgets.includes(s.fixed);
    const steps=fixed?s.fixed:sample.steps;
    const image=key+"_j"+steps;
    return {key,steps,image,sample,fixed,savedId:fixed?image+"@fixed":image};
  }
  // Previously saved thresholds belong to the old decoder only.
  const old=FLOW.cases[key];
  if(!old)return null;
  const gate=s.gate??FLOW.gate;
  const steps=gate===FLOW.gate?old.selected:old.error>gate?4:1;
  const image=key+"_n"+steps;
  return {key,steps,image,legacy:true,error:old.error,gate,
    savedId:gate===FLOW.gate?image:image+"@"+gate.toFixed(4)};
}

function flowSettings(id) {
  const joint=/^campus_(\d\d)_([A-Za-z_]+)_j([1-4])(@fixed)?$/.exec(id);
  const old=/^campus_(\d\d)_([A-Za-z_]+)_n[14](?:@(0\.\d{4}))?$/.exec(id);
  const match=joint||old;
  if(!match)return null;
  const settings={strategy:joint?"auto":"legacy",photo:match[1],style:match[2],refs:[0,1,2],
    fixed:joint?.[4]?Number(joint[3]):0,gate:old?.[3]?Number(old[3]):FLOW.gate};
  return decision(settings)?.savedId===id?settings:null;
}

function flowLabel(flow) {
  const name=flow.legacy?"历史二档":flow.fixed?"手动固定":"联合自适应";
  return `${name} · ${flow.steps} 步`;
}

function flowRecord(s,flow) {
  if(flow.legacy)return {...FLOW.model,source:"SCFlow-自适应验证-20261215",precomputed:true,sample_id:flow.key,
    policy:flow.gate===FLOW.gate?"frozen_coco_median":"threshold_replay",endpoint_relative_l2:flow.error,
    threshold:flow.gate,calibration_threshold:FLOW.gate,rule:"error > threshold ? 4 : 1",
    num_steps:flow.steps,nfe:flow.steps,reused_initial_velocity:flow.steps>1,style_weights:FLOW.weights[s.style]};
  const m=flow.sample;
  return {...JOINT.model,source:JOINT.source||"SCFlow-joint",precomputed:true,sample_id:flow.key,
    policy:flow.fixed?"joint_fixed":"joint_adaptive",num_steps:flow.steps,nfe:flow.steps,
    calibrated_steps:m.steps,difficulty_score:m.score,difficulty_features:m.features,
    run_signature:JOINT.run_signature,ddim_per_direction:m.ddim_per_direction,sdedit_strength:m.sdedit_strength,
    cuts:JOINT.cuts,rule:"1 + count(score > cut)",endpoint_relative_l2:m.gap,
    style_weights:m.weights,protection:m.protection,protection_type:"peak_mask_coefficient",
    reused_initial_velocity:!flow.fixed&&flow.steps>1};
}

function stepButtons(attribute) {
  return [0,...budgets].map(n=>`<button data-${attribute}="${n}">${n?n+" 步":"自动"}</button>`).join("");
}

function explainSteps() {
  show("积分步数怎么选",`<div class="text">
    <h3>先看图像和画风相差多远</h3>
    <p>从照片提取结构复杂度，再根据照片内容为同一画派的三张参考画分配权重，计算照片和融合画风的特征距离。模型试算一步，比较内容和风格两支预测的落点。</p>
    <h3>按难度分配 1 到 4 步</h3>
    <p>将三项信号归一化，按 40%、30%、30% 加权。起点算 1 步，难度每超过一个分界值就多算 1 步，恰好相等时留在较低档。</p>
    <p class="formula">${JOINT.cuts.map(v=>v.toFixed(5)).join("　 /　 ")}</p>
    <p>试算得到的起点速度可以复用，选中几步就调用几次速度网络。步数只计算特征积分，整图还需要反演和解码。步数越多，计算越细，画质仍要看实际结果。</p>
    <h3>解码时保护轮廓</h3>
    <p>照片中的结构越稀疏，模型越少重绘，越重视现有的轮廓。反演与去噪各走 8 到 12 步，单独计数。去噪时在建筑、船等轮廓处逐步混入同一时刻的原图特征，后期降低保护力度，让笔触显现。</p>
    <p class="fine">固定步数可以比较同一输入和同一解码设置下的实图。点「自动」或「重置」恢复实验选步。</p>
  </div>`);
}

function routeMarkup(s,link,flow=decision(s)) {
  const jump=`<a class="link" href="#adaptive">查看选步对比 ${icon("right")}</a>`;
  if(flow.legacy)return `<div class="card notice"><strong>历史二档 · ${flow.steps} 步</strong>
    首步相对差异 ${flow.error.toFixed(6)}，${flow.gate===FLOW.gate?"原实验":"收藏的"}阈值 ${flow.gate.toFixed(6)}。${link?jump:""}</div>`;
  const {sample:m,fixed,steps}=flow;
  return `<div class="flowStrip card">
    <div class="flowTitle"><span class="flowSymbol">${icon("route")}</span>
      <div><h2>${fixed?"固定步数对照":"联合自适应"}</h2><p>${["","单图参考","双参考融合","三参考融合"][s.refs.length]} · 均衡</p></div>
    </div>
    <div class="logic">
      <div><small>图像难度</small><strong title="${m.score}">${m.score.toFixed(3)}</strong></div>
      <span class="connector"></span>
      <div class="pathResult step${steps}"><strong>${fixed?"手动固定":"自动选中"} ${steps} 步</strong>
        <small>${fixed?`自动为 ${m.steps} 步`:`速度网络 ${steps} 次`}</small></div>
      <span class="connector"></span>
      <div><small>轮廓保护</small><strong title="逐步回注系数上限 ${m.protection}">峰值 ${Math.round(m.protection*100)}%</strong></div>
    </div>
    ${link?jump:`<button class="link" data-help="steps">选步原理 ${icon("info")}</button>`}
  </div>`;
}

function showDecision(item) {
  const area=$("#decision");
  area.hidden=!item.live&&!item.flow;
  if(item.live)area.innerHTML=routeMarkup(item.settings,false,liveDecision(item.live));
  else if(item.flow) area.innerHTML=routeMarkup(item.settings,true);
  else area.replaceChildren();
}

// The comparison page has a draft. Apply it explicitly to change the studio.
let demo;
function adaptivePage(){
  const active=decision(state);
  demo={strategy:"auto",photo:active?state.photo:"26",style:active?state.style:"Art_Nouveau",
    refs:[0,1,2],fixed:active?.fixed?state.fixed:0,plain:false,mask:false};
  const page=$("#adaptive");
  const scenes=FLOW.photos.map(id=>`<option value="${id}">${id} · ${esc(photoName(id))}</option>`);
  const styles=styleIds.map(id=>`<button data-demo-style="${id}">${DATA.styles[id]}</button>`);
  const subtitle=JOINT?"同一张照片、三幅参考画。切换积分步数，放大查看建筑边缘和画面纹理。":"历史二档实验 · 对照同一输入的 1 步和 4 步结果。";
  page.innerHTML=`<div class="title"><div><h1>自适应选步</h1><p>${subtitle}</p></div>
    <button class="primary" id="applyFlow">在创作台查看 ${icon("right")}</button></div>
    <article class="card analytics lab">
      <div class="flowOptions"><select aria-label="校园场景" id="demoScene">${scenes.join("")}</select>
        <div class="segments">${styles.join("")}</div>
        ${JOINT?`<div class="segments comparison" role="group" aria-label="对照方案">
          <button id="compareLegacy">历史二档</button><button id="comparePlain">关闭保护</button></div>
          <div class="segments stepChoices" role="group" aria-label="联合方案步数">${stepButtons("demo-step")}</div>`:""}
      </div>
      <div class="triptych">
        ${["original","baseline","joint"].map(name=>`<button class="arm" data-arm="${name}">
          ${name==="original"?'<span class="maskFrame"><img alt=""><canvas hidden width="96" height="96" id="maskOverlay" aria-hidden="true"></canvas></span>':'<img alt="">'}
          <span class="armCaption"></span></button>`).join("")}
      </div>
      <div class="maskBar" hidden>${maskControls("toggleMask")}</div>
      <div id="demoLogic" aria-live="polite"></div>
      <p id="compareHint"></p>
    </article>
    ${JOINT?`<article class="card analytics explanation">
      <div class="row"><h2>${icon("tune")}<span id="chosen"></span></h2>
        <span id="fusionWeights"></span></div>
      <div id="difficulty"></div>
      <p id="scoreRule"></p>
      <p id="redrawRule"></p>
    </article>`:""}
    <article class="card analytics budget">
      <div class="row"><h2>${icon("studio")}校园 72 组选步分布</h2>
        ${JOINT?`<div class="segments stepChoices" role="group" aria-label="矩阵步数">${stepButtons("matrix-step")}</div>`:""}</div>
      <div class="row"><div id="sampleCount"></div><p id="cost"></p></div>
      <div class="scroll"><div id="paths"></div></div>
      ${JOINT?'<p id="holdout"></p>':""}
      <p>点击格子查看对应作品。速度网络调用次数只反映积分计算量，整图还需反演和解码。</p>
    </article>`;
  $("#demoScene").onchange=e=>{demo.photo=e.target.value;drawFlow();};
  on("#toggleMask",toggleMask);
  on("#applyFlow",()=>{
    Object.assign(state,{strategy:"auto",photo:demo.photo,style:demo.style,fixed:demo.fixed,gate:FLOW.gate,refs:[0,1,2]});
    location.hash="studio";refresh();
  });
  $$("[data-demo-style]").forEach(btn=>btn.onclick=()=>{demo.style=btn.dataset.demoStyle;drawFlow();});
  if(JOINT){
    on("#compareLegacy",()=>{demo.plain=false;drawFlow();});
    on("#comparePlain",()=>{demo.plain=true;demo.fixed=0;drawFlow();});
    $$("[data-demo-step],[data-matrix-step]").forEach(btn=>btn.onclick=()=>{
      demo.fixed=Number(btn.dataset.demoStep??btn.dataset.matrixStep);
      if(demo.fixed)demo.plain=false;
      drawFlow();
    });
  }
  $$("[data-arm]").forEach(btn=>btn.onclick=()=>{
    const img=$("img",btn);
    if(!img.src)return;
    const title=photoName(demo.photo)+" · "+styleName(demo)+" · "+img.alt;
    const image=`<img class="enlarge" alt="${esc(img.alt)}" src="${img.src}">`;
    if(btn.dataset.arm!=="original"||!JOINT?.masks?.[demo.photo])return show(title,image,"full");
    show(title,`<div class="maskFrame">${image}<canvas width="96" height="96" aria-hidden="true" hidden></canvas></div>
      <div class="maskBar">${maskControls("fullMask")}</div>`,"full");
    on("#fullMask",toggleMask);
    drawMask();
  });
  on("#paths",e=>{
    const btn=e.target.closest("button");
    if(!btn)return;
    demo.photo=btn.dataset.p;demo.style=btn.dataset.s;
    drawFlow();page.scrollIntoView({block:"start"});
  });
  drawFlow();
}

function maskControls(id){
  return `<button class="link" id="${id}" aria-label="显示保护区域">${icon("image")}<span>显示保护区域</span></button>
    <span class="maskLegend" hidden title="96 × 96 空间权重，缩放到潜变量网格后随去噪进度衰减">青色越亮，轮廓保护越强</span>`;
}

function toggleMask(){
  demo.mask=!demo.mask;
  drawMask();
}

function drawMask(){
  const data=JOINT?.masks?.[demo.photo];
  const visible=!!(data&&demo.mask);
  $$(".maskBar").forEach(bar=>{
    bar.hidden=!data;
    $("button",bar).setAttribute("aria-pressed",visible);
    $("button span",bar).textContent=visible?"隐藏保护区域":"显示保护区域";
    $(".maskLegend",bar).hidden=!visible;
  });
  // Use only the recorded mask. CSS interpolates the 96×96 alpha layer over
  // the center-cropped square, including in the enlarged original view.
  $$(".maskFrame canvas").forEach(canvas=>{
    canvas.hidden=!visible;
    if(!visible||canvas.dataset.maskFor===demo.photo)return;
    paintMask(canvas,data);
    canvas.dataset.maskFor=demo.photo;
  });
}

function paintMask(canvas,data){
  const values=atob(data);
  const ctx=canvas.getContext("2d");
  const map=ctx.createImageData(canvas.width,canvas.height);
  for(let i=0;i<values.length;i++){
    const j=4*i;
    map.data[j]=52;map.data[j+1]=255;map.data[j+2]=227;
    map.data[j+3]=.8*values.charCodeAt(i);
  }
  ctx.putImageData(map,0,0);
}

function drawArm(name,key,label,picked=false) {
  const btn=$(`[data-arm="${name}"]`),img=$("img",btn);
  btn.classList.toggle("picked",picked);
  img.alt=label;
  $(".armCaption",btn).innerHTML=`${label}${picked?`<b>${icon("check")}当前</b>`:""}`;
  if(btn.dataset.key===key)return;
  img.removeAttribute("src");
  btn.dataset.key=key;
  media(key).then(src=>{if(btn.dataset.key===key)img.src=src;}).catch(e=>{
    if(btn.dataset.key===key){delete btn.dataset.key;toast(e.message);}
  });
}

function drawDifficulty(m){
  $("#redrawRule").textContent=`这张照片的重绘强度为 ${Math.round(100*m.sdedit_strength)}%，反演与去噪各 ${m.ddim_per_direction} 步。轮廓越稀疏，重绘越少，现有边缘的保护越强。`;
  $("#chosen").textContent=`为什么自动选 ${m.steps} 步？`;
  $("#fusionWeights").textContent="三幅参考画权重　"+m.weights.map(w=>(100*w).toFixed(1)+"%").join(" / ");
  const parts=[["照片结构","structure",40],["画风距离","distance",30],["首步预测差异","gap",30]];
  $("#difficulty").innerHTML=parts.map(([label,key,weight])=>`<div title="${m.features[key]}">
    <span>${label} × ${weight}%</span><strong>${m.features[key].toFixed(3)}</strong>
    <meter min="0" max="1" value="${m.features[key]}"></meter></div>`).join("");
  const points=JOINT.cuts.map(v=>v.toFixed(5)).join("、");
  $("#scoreRule").innerHTML=`三项归一化后加权得到难度 <strong title="${m.score}">${m.score.toFixed(5)}</strong>。从 1 步开始，每超过一个分界值（${points}）就多算 1 步。`;
}

function drawFlow(){
  const flow=decision(demo);
  $("#demoScene").value=demo.photo;
  $$("[data-demo-style]").forEach(btn=>btn.setAttribute("aria-pressed",btn.dataset.demoStyle===demo.style));
  $("#demoLogic").innerHTML=routeMarkup(demo,false);
  drawArm("original",demo.photo,"原始照片");
  drawMask();
  if(flow.legacy){
    drawArm("baseline",flow.key+"_n1","历史 · 1 步",flow.steps===1);
    drawArm("joint",flow.key+"_n4","历史 · 4 步",flow.steps===4);
  }else{
    $("#comparePlain").setAttribute("aria-pressed",demo.plain);
    $("#compareLegacy").setAttribute("aria-pressed",!demo.plain);
    $$("[data-demo-step],[data-matrix-step]").forEach(btn=>
      btn.setAttribute("aria-pressed",Number(btn.dataset.demoStep??btn.dataset.matrixStep)===demo.fixed));
    const prior=FLOW.cases[flow.key].selected;
    if(demo.plain)drawArm("baseline",flow.key+"_plain",`关闭保护 · ${flow.steps} 步`);
    else drawArm("baseline",flow.key+"_n"+prior,`历史二档 · ${prior} 步`);
    drawArm("joint",flow.image,flowLabel(flow),true);
    $("#compareHint").textContent=demo.plain?
      "中图与右图的步数、参考画相同，仅中图关闭轮廓保护。点固定步数可切回历史对照。":
      "历史二档只选 1 或 4 步，解码设置也不同。点「关闭保护」可在同一自动步数下比较轮廓变化。";
    drawDifficulty(flow.sample);
  }
  drawPaths(flow);
}

function drawPaths(flow) {
  const counts=[0,0,0,0],held=[0,0,0,0];
  const pilots=new Set(JOINT?(JOINT.pilot??photoIds):[]);
  let automatic=0;
  const columns=FLOW.photos.map(id=>pilots.has(id)?`<small class="pilot" title="校准照片">${id}*</small>`:`<small>${id}</small>`).join("");
  const rows=styleIds.map(style=>{
    const cells=FLOW.photos.map(photo=>{
      const d=decision({...demo,photo,style});
      counts[d.steps-1]++;
      automatic+=d.sample?.steps??d.steps;
      if(d.sample&&!pilots.has(photo))held[d.sample.steps-1]++;
      const reason=d.legacy?"历史二档":`难度 ${d.sample.score.toFixed(4)} · 自动 ${d.sample.steps} 步`;
      const desc=`${photoName(photo)} · ${DATA.styles[style]} · ${reason}${d.fixed?" · 固定 "+d.steps+" 步":""}`;
      return `<button class="step${d.steps}" data-steps="${d.steps}" data-p="${photo}" data-s="${style}" aria-pressed="${flow.key===d.key}"
        aria-label="${esc(desc)}" title="${esc(desc)}">${d.steps}</button>`;
    });
    return `<span>${DATA.styles[style]}</span>${cells.join("")}`;
  });
  $("#paths").innerHTML=`<span>照片编号</span>${columns}${rows.join("")}`;
  const total=FLOW.photos.length*styleIds.length;
  $("#sampleCount").innerHTML=(flow.legacy?[1,4]:budgets).map(n=>`<span class="step${n}">${n} 步 · ${counts[n-1]} 组</span>`).join("");
  if(JOINT)$("#holdout").innerHTML=`带 * 的 6 张照片用于校准。其余 54 组自动选步分布　${held.map((v,i)=>`${i+1} 步 <strong>${v}</strong> 组`).join("　")}`;
  const fixed=flow.fixed?flow.steps:4;
  $("#cost").innerHTML=`${flow.legacy?"历史二档":"联合自动"}共调用 <strong>${automatic}</strong> 次速度网络，固定 ${fixed} 步共调用 <strong>${fixed*total}</strong> 次。`;
}

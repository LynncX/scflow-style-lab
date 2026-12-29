// Run against a built offline copy. Requires Playwright and a local Chromium browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {createHash} = require("node:crypto");
const {chromium} = require("playwright");

const root = path.resolve(process.argv[2] || path.join(__dirname,"../../../02-结课成果/SCFlow工作台"));
const output = path.resolve(process.argv[3] || path.join(__dirname,"../runs/studio-smoke"));
const input = file=>path.join(root,"campus",file);
const url = pathToFileURL(path.join(root,"index.html")).href;
fs.mkdirSync(output,{recursive:true});

const digest = bytes=>createHash("sha256").update(bytes).digest("hex");
function expectedImage(key) {
  const source=fs.readFileSync(path.join(root,"media",key+".js"),"utf8");
  return digest(Buffer.from(source.split(";base64,")[1].split('"')[0],"base64"));
}
// Read the actual uncompressed download, including its PNGs and parameters.
function unpack(file) {
  const data=fs.readFileSync(file), files={};
  for(let pos=0;data.readUInt32LE(pos)===0x04034b50;){
    assert.equal(data.readUInt16LE(pos+8),0);
    const n=data.readUInt16LE(pos+26), size=data.readUInt32LE(pos+18);
    const name=data.toString("utf8",pos+30,pos+30+n);
    const start=pos+30+n+data.readUInt16LE(pos+28);
    files[name]=data.subarray(start,start+size);
    pos=start+size;
  }
  return files;
}

async function test() {
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH});
  const page = await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
  const faults = [];
  page.on("pageerror",error=>{faults.push(error.message);console.error(error);});
  page.on("requestfailed",request=>faults.push(request.url().slice(0,120)));
  page.on("request",request=>{if(/^https?:/.test(request.url()))faults.push("Unexpected network request");});
  const click = selector=>page.locator(selector).click();
  const text = selector=>page.locator(selector).innerText();
  const ready = ()=>page.waitForSelector("#download:enabled");
  const close = ()=>page.keyboard.press("Escape");
  const checkImage = async (selector,key)=>{
    const img=page.locator(selector+"[src]");
    await img.evaluate(el=>el.decode());
    const src=await img.getAttribute("src");
    assert.equal(digest(Buffer.from(src.split(",")[1],"base64")),expectedImage(key),key);
  };
  const settings = async ()=>{
    await click("#more");
    return JSON.parse(fs.readFileSync(await download('[data-save="json"]'),"utf8"));
  };
  // The mask is photo-dependent. Compare every alpha sample with its source
  // to catch stale overlays after changing scenes or opening a full-size view.
  const checkMask = async (selector,photo)=>{
    const canvas=page.locator(selector);
    assert.ok(await canvas.isVisible(),"Protection mask should be visible");
    const {width,height,alpha}=await canvas.evaluate(el=>{
      const {width,height}=el;
      const pixels=el.getContext("2d").getImageData(0,0,width,height).data;
      return {width,height,alpha:[...pixels.filter((v,i)=>i%4===3)]};
    });
    const raw=Buffer.from(jointMasks[photo],"base64");
    assert.deepEqual([width,height,raw.length],[96,96,96*96]);
    assert.ok(alpha.every((v,i)=>Math.abs(v-.8*raw[i])<=1),"Unexpected overlay strength for "+photo);
  };
  let jointMasks;
  const screenshot = async (name,fullPage=false)=>{
    await page.waitForSelector("#toast",{state:"hidden"});
    await page.evaluate(()=>Promise.all([...document.images].filter(i=>i.src&&i.offsetHeight&&i.loading!=="lazy").map(i=>i.decode())));
    await page.screenshot({path:path.join(output,name+".png"),fullPage});
  };
  const download = async selector=>{
    const [result] = await Promise.all([page.waitForEvent("download"),click(selector)]);
    const target = path.join(output,result.suggestedFilename());
    await result.saveAs(target);
    return target;
  };
  page.setDefaultTimeout(12000);
  try {
    await page.goto(url);
    await page.waitForSelector("#decision .logic");
    await ready();
    assert.equal(await text("#name strong"),"天鹅湖");
    assert.equal(await page.locator("#scores,.stat").count(),0);
    assert.equal(await text("#name span"),"新艺术");
    assert.equal(await page.isVisible("#gate"),false);
    const {joint,adaptive}=await page.evaluate(()=>({joint:DATA.joint,adaptive:DATA.adaptive}));
    assert.ok(joint,"This acceptance suite needs the joint experiment data");
    const lake="campus_26_Art_Nouveau", example=joint.cases[lake];
    assert.equal(Object.keys(joint.cases).length,72);
    assert.equal(joint.cuts.length,3);
    const counts=[0,0,0,0];
    for(const sample of Object.values(joint.cases)){
      const {score,features:f,steps}=sample;
      assert.ok(Math.abs(.4*f.structure+.3*f.distance+.3*f.gap-score)<1e-5);
      assert.equal(steps,joint.cuts.filter(c=>score>c).length+1);
      counts[steps-1]++;
    }
    assert.ok(counts.every(Boolean),"All four budgets must appear in the measured run");
    const total=counts.reduce((t,n,i)=>t+(i+1)*n,0);
    await checkImage("#stage .original img","26");
    await checkImage("#stage .result img",lake+"_j"+example.steps);
    assert.equal(await page.locator('#photos [data-auto-budget]').count(),6);
    const styleRoutes=await page.locator('#styles [data-auto-budget]').evaluateAll(tiles=>tiles.map(t=>[t.dataset.id,+t.dataset.autoBudget]));
    assert.equal(styleRoutes.length,3);
    for(const [s,n] of styleRoutes)assert.equal(n,joint.cases["campus_26_"+s].steps);
    assert.equal(await page.getAttribute('[data-strategy="auto"]','aria-pressed'),"true");
    assert.equal(await page.isVisible("#stage .pair"),true,"Show both full frames before any user interaction");
    assert.match(await text("#decision"),/图像难度[\s\S]*轮廓保护/);
    await screenshot("desktop");
    const first=await settings();
    assert.equal(first.nfe,example.steps);
    assert.equal(first.policy,"joint_adaptive");
    assert.equal(first.difficulty_score,example.score);
    assert.deepEqual(first.difficulty_features,example.features);
    assert.deepEqual(first.style_weights,example.weights);
    assert.deepEqual(first.cuts,joint.cuts);
    assert.equal(first.protection,example.protection);
    assert.equal(first.ddim_per_direction,example.ddim_per_direction);
    assert.equal(first.sdedit_strength,example.ddim_per_direction/25);
    assert.equal(first.run_signature,joint.run_signature);
    assert.equal(first.threshold,undefined);
    assert.equal(first.references.length,3);
    assert.equal(first.endpoint_relative_l2,example.gap);
    assert.equal(first.reused_initial_velocity,example.steps>1);
    await click('[data-help="steps"]');
    await page.waitForSelector("#modal .formula");
    await close();
    await click("#refs");
    await page.waitForSelector("#refList [data-ref]");
    assert.equal(await page.locator("#refList [data-weight]").count(),3);
    await close();
    const fixed=example.steps===2?3:2;
    await click('[data-step="'+fixed+'"]');
    await ready();
    const manual=await settings();
    assert.equal(await page.locator('[data-auto-budget]').count(),0);
    assert.equal(manual.policy,"joint_fixed");
    assert.equal(manual.calibrated_steps,example.steps);
    assert.equal(manual.nfe,fixed);
    assert.equal(manual.reused_initial_velocity,false);
    assert.equal(digest(fs.readFileSync(await download("#download"))),expectedImage(lake+"_j"+fixed));
    await click("#like");
    await click("#reset");
    await ready();
    assert.equal(await page.getAttribute('[data-step="0"]',"aria-pressed"),"true");
    await checkImage("#stage .result img",lake+"_j"+example.steps);
    await click('#styles [data-id="Cubism"]');
    await ready();
    for(const p of ["30","26","38","02"]){
      const n=joint.cases["campus_"+p+"_Cubism"].steps;
      assert.equal(await page.getAttribute('#photos [data-id="'+p+'"]','data-auto-budget'),String(n));
    }
    await click('#styles [data-id="Art_Nouveau"]');
    await ready();
    await click("#decision a");
    await page.waitForSelector("#paths button");
    assert.equal(await page.locator("#paths button").count(),72);
    const held=[0,0,0,0];
    for(const [key,m] of Object.entries(joint.cases))
      if(!joint.pilot.includes(key.slice(7,9)))held[m.steps-1]++;
    assert.equal(held.reduce((a,b)=>a+b,0),54);
    assert.equal(await page.locator("#paths .pilot").count(),6);
    assert.deepEqual(await page.locator("#holdout strong").allTextContents(),held.map(String));
    for(const cell of await page.locator("#paths button").evaluateAll(btns=>btns.map(b=>[b.dataset.p,b.dataset.s,b.textContent])))
      assert.equal(+cell[2],joint.cases["campus_"+cell[0]+"_"+cell[1]].steps);
    assert.ok((await text("#cost")).includes(String(total)));
    await checkImage('[data-arm="original"] img',"26");
    await checkImage('[data-arm="baseline"] img',lake+"_n"+adaptive.cases[lake].selected);
    await checkImage('[data-arm="joint"] img',lake+"_j"+example.steps);
    await screenshot("adaptive",true);
    jointMasks=joint.masks;
    if(jointMasks){
      assert.ok(await page.isVisible("#toggleMask"),"Missing protection toggle");
      assert.ok(!await page.isVisible("#maskOverlay"));
      await click("#toggleMask");
      await checkMask("#maskOverlay","26");
      await screenshot("mask");
      await click('[data-arm="original"]');
      await checkMask("#modal canvas","26");
      await click("#fullMask");
      assert.ok(!await page.isVisible("#modal canvas"));
      await close();
      assert.ok(!await page.isVisible("#maskOverlay"));
      await click("#toggleMask");
      await page.selectOption("#demoScene","01");
      await checkMask("#maskOverlay","01");
      await checkImage('[data-arm="original"] img',"01");
      await click("#toggleMask");
      await page.selectOption("#demoScene","26");
    }else assert.ok(!await page.isVisible("#toggleMask"));
    for(const n of [1,2,3,4]){
      await click('[data-demo-step="'+n+'"]');
      await checkImage('[data-arm="joint"] img',lake+"_j"+n);
      assert.equal(await page.locator('#paths [data-steps="'+n+'"]').count(),72);
      assert.deepEqual(await page.locator("#holdout strong").allTextContents(),held.map(String));
    }
    await click("#comparePlain");
    await checkImage('[data-arm="baseline"] img',lake+"_plain");
    await checkImage('[data-arm="joint"] img',lake+"_j"+example.steps);
    await screenshot("protection");
    await click('[data-arm="baseline"]');
    await checkImage("#modal .enlarge",lake+"_plain");
    await close();
    await click("#compareLegacy");
    for(const n of [1,2,3,4]){
      const cell=page.locator('#paths button[data-steps="'+n+'"]').first();
      const {p,s}=await cell.evaluate(el=>({...el.dataset}));
      await cell.click();
      await checkImage('[data-arm="joint"] img',"campus_"+p+"_"+s+"_j"+n);
      await checkImage('[data-arm="original"] img',p);
    }
    await page.selectOption("#demoScene","26");
    await click('[data-demo-style="Cubism"]');
    await checkImage('[data-arm="joint"] img',"campus_26_Cubism_j"+joint.cases.campus_26_Cubism.steps);
    await click('[data-p="01"][data-s="Art_Nouveau"]');
    await click("#applyFlow");
    await ready();
    await page.waitForSelector("#photos .extra");
    await click("#batch");
    await page.waitForSelector("#batchList button");
    assert.equal(await page.locator("#batchList button").count(),24);
    const pack=await download("#batchRun");
    const files=unpack(pack), params=JSON.parse(files["parameters.json"]);
    assert.equal(params.length,24);
    assert.equal(new Set(params.map(p=>p.id)).size,24);
    for(const item of params) {
      const n=joint.cases[item.sample_id].steps;
      assert.equal(item.policy,"joint_adaptive");
      assert.equal(item.nfe,n);
      assert.equal(digest(files[item.id+".png"]),expectedImage(item.sample_id+"_j"+n));
    }
    fs.renameSync(pack,path.join(output,"adaptive.zip"));
    await close();
    await click('[data-step="3"]');
    await ready();
    await click("#batch");
    await click("#selectAll");
    await click('[data-photo="26"]');
    await click('[data-photo="01"]');
    const fixedPack=unpack(await download("#batchRun"));
    const fixedParams=JSON.parse(fixedPack["parameters.json"]);
    assert.equal(fixedParams.length,2);
    for(const item of fixedParams){
      assert.equal(item.policy,"joint_fixed");
      assert.equal(item.num_steps,3);
      assert.equal(digest(fixedPack[item.id+".png"]),expectedImage(item.sample_id+"_j3"));
    }
    await close();
    await click('nav a[href="#gallery"]');
    await page.reload();
    await click('[data-saved="yes"]');
    await click('[data-open="'+lake+'_j'+fixed+'@fixed"]');
    await ready();
    assert.equal((await settings()).policy,"joint_fixed");
    await checkImage("#stage .result img",lake+"_j"+fixed);
    await click("#like");
    await click("#reset");
    await ready();
    await click('[data-strategy="grid"]');
    await ready();
    assert.equal(await page.isVisible("#decision"),false);
    console.log("PASS measured and fixed routes, 72 pairs, 24-image batch, saved settings, reference weights, baseline and no-mask. Counts:",counts);
    await click('[data-mode="slide"]');
    const box = await page.locator("#stage").boundingBox();
    await page.mouse.move(box.x+.44*box.width,box.y+.5*box.height);
    await page.mouse.down();
    await page.mouse.move(box.x+.7*box.width,box.y+.5*box.height,{steps:8});
    await page.mouse.up();
    assert.equal(await page.getAttribute(".grab","aria-valuenow"),"70");
    await page.locator(".grab").press("ArrowLeft");
    assert.equal(await page.getAttribute(".grab","aria-valuenow"),"68");
    await click("#expand");
    await page.waitForSelector("#big .photo.result img");
    await close();
    await click('[data-mode="pair"]');
    await click("#theme");
    await screenshot("pair");
    await click("#theme");
    await click('[data-mode="single"]');
    assert.equal(await page.locator("#stage .original").isVisible(),false);
    await click('[data-mode="slide"]');
    await click('[data-id="04"]');
    await click('[data-id="Cubism"]');
    await page.locator("#redraw").press("End");
    await page.locator("#alpha").press("Home");
    await ready();
    const png = await download("#download");
    assert.equal(path.basename(png),"04_Cubism_r7_a0.png");
    await click("#more");
    const json = JSON.parse(fs.readFileSync(await download('[data-save="json"]'),"utf8"));
    assert.equal(json.ddim_per_direction,18);
    assert.equal(json.ortho_style_alpha,0);
    assert.equal(json.references.length,3);
    await click("#more");
    const pair = fs.readFileSync(await download('[data-save="pair"]'));
    assert.equal(pair.readUInt32BE(16),1024);
    assert.equal(pair.readUInt32BE(20),512);
    await click("#more");
    await download('[data-save="zip"]');
    await click("#batch");
    await click("#selectAll");
    assert.equal(await page.isDisabled("#batchRun"),true);
    await click("#selectAll");
    await download("#batchRun");
    await close();
    console.log("PASS preview, parameters, four downloads and batch");
    await click("#like");
    await click('a[href="#gallery"]');
    await click('[data-saved="no"]');
    for (const button of await page.locator("[data-style]").all()) {
      await button.click();
      assert.equal(await page.locator("[data-open]").count(),30);
      await click('.shot:first-child [data-open]');
      await page.waitForSelector(".galleryStage .grab");
      await page.locator(".galleryStage img").evaluateAll(images=>Promise.all(images.map(img=>img.decode())));
      if(await button.innerText()==="后印象派") await screenshot("gallery-detail");
      await close();
    }
    await click('[data-style="Impressionism"]');
    await page.waitForTimeout(400);
    await screenshot("gallery");
    await click('[data-fav="csu_38_impressionism"]');
    await page.reload();
    await click('[data-saved="yes"]');
    assert.equal(await page.locator("[data-open]").count(),2);
    await click('[data-open="csu_38_impressionism"]');
    await click("#toStudio");
    await ready();
    assert.equal(await text("#name strong"),"银杏大道");
    await page.locator("#redraw").press("ArrowLeft");
    await page.locator("#redraw").press("ArrowLeft");
    await ready();
    assert.equal(await page.inputValue("#redraw"),"4");
    await click('a[href="#analysis"]');
    await click('[data-tab="joint"]');
    assert.equal(await page.locator("#analysis tbody tr").count(),8);
    assert.match(await text("#analysis"),/18 张照片.*54 组/);
    await page.selectOption('[data-field="subset"]',"all");
    assert.match(await text("#analysis"),/24 张照片.*72 组/);
    assert.equal(await text('[data-arm-result="joint"] td:nth-child(2)'),(total/72).toFixed(2));
    await screenshot("joint-analysis");
    await click('[data-tab="matrix"]');
    await page.selectOption('[data-field="photo"]',"02");
    await page.selectOption('[data-field="style"]',"Art_Nouveau");
    assert.equal(await page.locator("[data-grid]").count(),25);
    await page.waitForFunction(()=>[...document.querySelectorAll("[data-grid] img")].slice(0,10).every(i=>i.naturalWidth===512));
    await screenshot("matrix");
    await click('[data-tab="benchmark"]');
    assert.equal(await page.locator("#analysis tbody tr").count(),7);
    await page.selectOption('[data-field="sample"]',"Realism");
    await click('[data-big="A5"]');
    await page.waitForSelector(".enlarge");
    await close();
    await screenshot("benchmark");
    await click('[data-tab="matrix"]');
    await click('[data-grid="02_Art_Nouveau_r3_a2"]');
    await ready();
    assert.equal(await text("#name strong"),"和平楼");
    console.log("PASS all 8 gallery filters, detail previews, favorites, matrix and benchmark");
    await click("#refs");
    await click('[data-ref="2"]');
    await click('[data-ref="1"]');
    await click("#applyRefs");
    await ready();
    assert.equal(await text("#engine"),"本地预览");
    assert.equal(await page.locator(".stat").count(),0);
    await page.setInputFiles("#files",[input("01.jpg"),input("03.jpg")]);
    await page.waitForSelector("#customPhotos .tile");
    await ready();
    await click("#customRef");
    await page.setInputFiles("#refInput",[input("09.jpg"),input("04.jpg")]);
    await page.waitForSelector('[data-ref="1"]');
    await click("#applyRefs");
    await ready();
    await screenshot("local");
    await click("#more");
    const preview=JSON.parse(fs.readFileSync(await download('[data-save="json"]'),"utf8"));
    assert.equal(preview.model_inference,false);
    assert.equal(preview.references.length,2);
    assert.equal(preview.metrics,undefined);
    await click("#removePhotos");
    await click('[data-id="Impressionism"]');
    await click("#reset");
    await ready();
    await click("#guide");
    await close();
    await click('[data-strategy="auto"]');
    await ready();
    assert.equal((await settings()).policy,"joint_adaptive");
    console.log("PASS multi-file upload, single/multi-reference preview, provenance and reset");
    for (const width of [1366,1024,901,820,680,390,320]) {
      await page.setViewportSize({width,height:width<900?844:768});
      for (const tab of ["adaptive","gallery","analysis","studio"]) {
        await click(`nav a[href="#${tab}"]`);
        await page.waitForSelector("#"+tab);
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width,tab+" overflows at "+width);
        if(width===390&&tab==="adaptive")await screenshot("mobile-adaptive",true);
      }
      if(width===390) await screenshot("mobile");
    }
    console.log("PASS 7 viewport widths");
    assert.deepEqual(faults,[]);
    console.log("PASS no page errors, failed resources or network requests");
  } finally {
    await browser.close();
  }
}
test().catch(error=>{console.error(error);process.exitCode=1;});

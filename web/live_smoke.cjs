// Only use the course samples on the configured GPU server. Each click makes a real inference request.
const {chromium}=require("playwright");
const fs=require("node:fs"), path=require("node:path"), assert=require("node:assert/strict");
const {createHash}=require("node:crypto");
const host="http://127.0.0.1:18765";
const root=path.resolve(process.argv[2] || path.join(__dirname,"../../../02-结课成果/SCFlow工作台"));
const out=path.resolve(__dirname,"../runs/live-smoke");
fs.mkdirSync(out,{recursive:true});
const digest=b=>createHash("sha256").update(b).digest("hex");

async function run(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH});
  const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
  const errors=[], requests=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",r=>{
    const url=r.url();
    if(/^https?:/.test(url)&&!url.startsWith(host+"/"))errors.push("Off-site request");
    if(url===host+"/api/transfer"){
      const q=r.postDataJSON();
      requests.push({keys:Object.keys(q).sort(),steps:q.steps,style:q.style,refs:q.refs.length,
        ortho_alpha:q.ortho_alpha,protection_scale:q.protection_scale});
    }
  });
  const screenshot=async name=>{
    await page.waitForTimeout(450);
    await page.screenshot({path:path.join(out,name+".png"),fullPage:true});
  };
  const download=async (selector,file)=>{
    const [d]=await Promise.all([page.waitForEvent("download"),page.click(selector)]);
    await d.saveAs(path.join(out,file));
    return fs.readFileSync(path.join(out,file));
  };
  const ready=()=>page.waitForSelector('#livePanel[data-phase="ready"] #transfer:enabled');
  async function transfer(name,style,refs,steps,alpha=0.5,protect=1.0){
    const before=await page.getAttribute("#stage .result img","src");
    const count=requests.length;
    const response=page.waitForResponse(r=>r.url()===host+"/api/transfer",{timeout:880000});
    await page.click("#transfer");
    await page.waitForSelector('#livePanel[data-phase="running"]',{timeout:8000});
    assert.ok(await page.isDisabled("#download"));
    console.log("Submitting",name);
    const r=await response,result=await r.json();
    if(!r.ok())throw Error(r.status()+" "+result.error);
    await page.waitForSelector('#livePanel[data-phase="done"]',{timeout:12000});
    assert.equal(requests.length,count+1);
    assert.deepEqual(requests[count],{
      keys:["image","ortho_alpha","protection_scale","refs","steps","style"],
      steps,style,refs,ortho_alpha:alpha,protection_scale:protect
    });
    const p=result.params;
    assert.equal(p.model_inference,true);
    assert.equal(p.precomputed,false);
    assert.equal(p.policy,steps?"live_fixed":"live_adaptive");
    assert.ok(Math.abs(p.ortho_style_alpha-alpha)<1e-6);
    assert.ok(Math.abs(p.protection_scale-protect)<1e-6);
    assert.equal(p.style_weights.length,refs);
    assert.ok(Math.abs(p.style_weights.reduce((a,b)=>a+b,0)-1)<1e-5);
    assert.equal(p.nfe,steps||p.calibrated_steps);
    assert.equal(p.num_steps,p.nfe);
    assert.equal(p.calibrated_steps,1+p.cuts.filter(c=>p.difficulty_score>c).length);
    assert.equal(p.calibration_signature,await page.evaluate(()=>DATA.joint.run_signature));
    assert.equal(Buffer.from(result.mask,"base64").length,96*96);
    assert.match(await page.innerText("#engine"),/实时迁移/);
    assert.match(await page.innerText("#decision"),new RegExp(p.nfe+" 步"));
    const after=await page.getAttribute("#stage .result img","src");
    assert.notEqual(before,after);
    assert.equal(after===result.image,true);
    assert.notEqual(p.input_sha256,p.output_sha256);
    const bytes=await download("#download",name+"-result.png");
    assert.equal(digest(bytes),p.output_sha256);
    assert.equal(bytes.readUInt32BE(16),512);
    assert.equal(bytes.readUInt32BE(20),512);
    await page.click("#more");
    const saved=JSON.parse(await download('[data-save="json"]',name+".json"));
    assert.equal(saved.output_sha256,p.output_sha256);
    assert.equal(saved.model_inference,true);
    assert.ok(Math.abs(saved.ortho_style_alpha-alpha)<1e-6);
    assert.ok(Math.abs(saved.protection_scale-protect)<1e-6);
    await page.click("#more");
    const pack=await download('[data-save="zip"]',name+".zip");
    assert.ok(pack.includes(bytes));
    await screenshot(name);
    await page.click("#liveMask");
    await page.waitForSelector("#liveOverlay");
    await screenshot(name+"-mask");
    await page.click("#liveMask");
    console.log("PASS",name,p.policy,p.nfe,"NFE",p.ddim_per_direction,"DDIM",p.elapsed_ms,"ms",p.output_sha256);
    return p;
  }
  try {
    page.setDefaultTimeout(15000);
    await page.goto(host);
    await page.waitForSelector("#decision .logic");
    await page.waitForSelector("#warmup",{timeout:3000});
    if(await page.isEnabled("#warmup"))await page.click("#warmup");
    await page.waitForSelector('.status[data-state="starting"],.status[data-state="ready"]');
    assert.ok(await page.evaluate(()=>!DATA.joint.cases.campus_16_Art_Nouveau));
    await page.setInputFiles("#files",path.join(root,"campus/16.jpg"));
    await ready();
    assert.match(await page.innerText("#liveNotice"),/上传至.*GPU/);
    await screenshot("upload");
    assert.equal(requests.length,0);
    const a=await transfer("automatic","Art_Nouveau",3,0);
    await page.waitForSelector('.status[data-state="ready"]');
    await page.click('#styles [data-id="Cubism"]');
    await ready();
    await page.click('#stepper [data-step="2"]');
    await ready();
    await page.locator("#liveAlpha").fill("0.65");
    await page.locator("#liveProtect").fill("0.8");
    const b=await transfer("fixed","Cubism",3,2,0.65,0.8);
    assert.equal(a.input_sha256,b.input_sha256);
    assert.notEqual(a.output_sha256,b.output_sha256);
    await page.click("#reset");
    await page.setInputFiles("#files",path.join(root,"campus/34.jpg"));
    await ready();
    await page.click("#customRef");
    const refs=["Impressionism_0","Impressionism_1"].map(key=>{
      const data=fs.readFileSync(path.join(root,"media/"+key+".js"),"ascii");
      const ext=data.includes("image/jpeg")?"jpeg":"png";
      return {name:key+"."+ext,mimeType:"image/"+ext,buffer:Buffer.from(data.split(";base64,")[1].split('"')[0],"base64")};
    });
    await page.setInputFiles("#refInput",refs);
    await page.waitForSelector('#refList [data-ref="1"]');
    await page.click("#applyRefs");
    await ready();
    await page.click('#stepper [data-step="0"]');
    await ready();
    assert.equal(requests.length,2);
    const c=await transfer("custom","custom",2,0);
    assert.notEqual(a.input_sha256,c.input_sha256);
    await page.click("#removePhotos");
    assert.equal(await page.locator("#customPhotos .tile").count(),0);
    assert.deepEqual(errors,[]);
    console.log("PASS live upload and opt-in, custom references, measured routes, mask, PNG/JSON/ZIP and reset");
  } catch(error){
    console.error("Live status",await page.locator("#liveStatus").textContent().catch(()=>""));
    await screenshot("failed");
    throw error;
  } finally {await browser.close()}
}
run().catch(e=>{console.error(String(e).slice(0,550),e.stack?.split("\n").filter(x=>x.includes("live_smoke.cjs")).join("\n"));process.exitCode=1});

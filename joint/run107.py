"""Run 24 campus photos × 3 styles. One dedicated process per GPU, no shared writes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from policy import (PILOT, allocate, calibrate, structure, integrate, apply_anchor,
                    blend_strength, mask_at, direction_steps)

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SCFLOW_DATA", Path.home()))
SRC = Path(os.environ.get("SCFLOW_SRC",DATA/"Experiments/scflow-member2-8fd7494"))
BASE = DATA/"Results/scflow_campus_closeout_v1/generation"
STYLES = ("Art_Nouveau", "Cubism", "Impressionism")
MODEL = dict(seed=2025, image_size=512, style_fusion="content_aware", style_temperature=.05,
             style_content_weight=.5, style_norm_preserve=True, endpoint_pool="slerp",
             ortho_style_alpha=.50, ddim_steps=25, redraw_policy="8 + round(4 * structure_normalized)",
             cfg_scale=6.2, prompt="", negative_prompt="photograph, photorealistic, raw photo, blurry, distorted, watermark",
             use_ddim_inv=True, decoder_sampler="ddim", ode_method="euler")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_row(path, item):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(item,allow_nan=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def restore(path, signature):
    done = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        sid = row["sid"]
        if (sid in done or row["run_signature"]!=signature or
                sha(path.parent/"images"/(sid+".png"))!=row["sha256"]):
            raise ValueError(f"Invalid previous result {sid}")
        done[sid]=row
    return done


def inputs():
    manifest = BASE/"plan.json"
    if sha(manifest)!="67b865fece12ce5971665c1f4408c67b39fe31167a82d8d68827c74a67d6a1a9":
        raise ValueError("Campus plan changed")
    plan = json.loads(manifest.read_text())
    def verified(record):
        path = BASE/record["file"]
        if sha(path)!=record["sha256"]:
            raise ValueError(path)
        return path
    photos = {r["content_id"][-2:]:verified(r) for r in plan["content"]}
    refs = {s:[verified(r) for r in plan["reference_sources"][s]] for s in STYLES}
    if len(photos)!=24 or any(len(p)!=3 for p in refs.values()):
        raise ValueError("Expected 24 photos and three references per style")
    return {(p,s):(path,refs[s]) for p,path in photos.items() for s in STYLES}


def job_order(rows):
    first=["26","38","02","04","30","36"]
    return sorted(rows, key=lambda k:(first.index(k[0]) if k[0] in first else 6,k[0],STYLES.index(k[1])))


def shard(items, gpu):
    return items[gpu::2]


def arm_plan(steps):
    return [("joint",steps,True),("plain",steps,False)]+[(f"fixed{n}",n,True) for n in range(1,5)]


def place_decoder(mod, device):
    # unclip_sample(device=None) uses the Lightning parent's device. Keep the
    # unused EMA copy off the GPU as this benchmark explicitly calls mod.model.
    ema = mod.ema_model
    try:
        mod.ema_model = None
        mod.to(device)
    finally:
        mod.ema_model = ema
    if any(part.device != device for part in (mod,mod.unclip_model)):
        raise RuntimeError("Decoder and parent are on different devices")


def launch_model(rows):
    import torch
    from omegaconf import OmegaConf
    from backends.scflow import CLIPEncoder
    pkg = SRC/"third_party/scflow_pkg"
    sys.path[:0] = [str(pkg),str(pkg/"scflow")]
    from scflow.trainer_module import TrainerModuleSCFlow
    for name in ("v2-1-stable-unclip-l-inference.yaml","ViT-L-14_stats.th"):
        if sha(pkg/name)!=sha(pkg/"configs"/name):
            raise ValueError(name)
    bank = {}
    encoder = CLIPEncoder(torch.device("cuda:0"))
    for path in sorted({p for content,rs in rows.values() for p in (content,*rs)}):
        bank[path]=encoder.encode_image(path).detach().float().cpu().reshape(1,768)
    del encoder
    torch.cuda.empty_cache()
    print("CLIP ready",len(bank),flush=True)
    os.chdir(pkg)
    cfg = OmegaConf.load(pkg/"inference.yaml")
    mod = TrainerModuleSCFlow(fm_cfg=cfg.model.fm,test_vis=True,
             unclip_ckpt=str(SRC/"ckpts/sd21-unclip-l.ckpt"),val_step_num=1,reverse_inference=False)
    weight = torch.load(str(SRC/"ckpts/scflow_last.ckpt"),map_location="cpu",mmap=True)
    mod.load_state_dict(weight["state_dict"],strict=False)
    del weight
    mod.eval()
    place_decoder(mod,torch.device("cuda:0"))
    print("SCFlow and decoder ready",flush=True)
    return mod, bank


class GuardedTrajectory:
    """Keep the latent after each inversion step. x_prev at index k matches history[k]."""
    def __init__(self, sampler):
        self.encode = sampler.encode
        self.advance = sampler.p_sample_ddim
        sampler.encode = self.invert
        sampler.p_sample_ddim = self.reverse
        self.last = None

    def invert(self,x,c,n):
        import torch
        def token(t):
            if isinstance(t,dict):
                return tuple((k,token(v)) for k,v in sorted(t.items()))
            if isinstance(t,(tuple,list)):
                return tuple(map(token,t))
            if isinstance(t,torch.Tensor):
                return (str(t.dtype),tuple(t.shape),hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).digest())
            return t
        k = (token(x),token(c),int(n))
        self.cached = k==self.last
        if not self.cached:
            _, details = self.encode(x,c,n,return_intermediates=n)
            if details["intermediate_steps"]!=list(range(n)):
                raise ValueError("DDIM inversion history incomplete")
            self.history = [x.clone()]+[h.detach().clone() for h in details["intermediates"]]
            self.last = k
        mask = torch.as_tensor(self.edges,device=x.device)[None,None]
        self.mask = torch.nn.functional.interpolate(mask, size=x.shape[2:],mode="bilinear",align_corners=False)
        self.count = 0
        return self.history[-1].clone(),None

    def reverse(self,x,c,t,index,**kwargs):
        latent, clean = self.advance(x,c,t,index,**kwargs)
        total = len(self.history)-1
        if index!=total-self.count-1:
            raise ValueError("Unexpected DDIM index")
        self.count+=1
        if self.strength:
            w = mask_at(self.mask,index,total,self.strength).to(dtype=latent.dtype)
            latent = apply_anchor(latent,self.history,index,w).to(dtype=latent.dtype)
        return latent,clean


def main(gpu,limit):
    import fcntl
    handle=(ROOT/f"gpu{gpu}.lock").open("a")
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import torch
    from backends.style_fusion import fuse_style_features, pool_endpoints, apply_ortho_style_residual
    torch.set_grad_enabled(False)
    if str(gpu)!=os.environ["CUDA_VISIBLE_DEVICES"] or not torch.cuda.is_available():
        raise RuntimeError("GPU isolation failed")
    torch.manual_seed(MODEL["seed"])
    model_info=json.loads((BASE/"scflow/model.json").read_text())
    for key,file in (("scflow","scflow_last.ckpt"),("unclip","sd21-unclip-l.ckpt")):
        if sha(SRC/"ckpts"/file)!=model_info["weights_sha256"][key]:
            raise ValueError(file+" checkpoint mismatch")
    print("Checked checkpoints", flush=True)
    rows=inputs()
    out=ROOT/"images"
    out.mkdir(exist_ok=True)
    script_hashes={p.name:sha(p) for p in [ROOT/"run107.py",ROOT/"policy.py",SRC/"src/backends/style_fusion.py",
         SRC/"third_party/scflow_pkg/scflow/trainer_module.py",
         SRC/"third_party/scflow_pkg/scflow/ldm/models/diffusion/ddim.py"]}
    signature=hashlib.sha256(json.dumps(script_hashes,sort_keys=True).encode()).hexdigest()
    journal=ROOT/f"rows{gpu}.jsonl"
    done=restore(journal,signature)
    jobs=shard(job_order(rows),gpu)
    if limit: jobs=jobs[:limit]
    mod, bank=launch_model(rows)
    guard = GuardedTrajectory(mod.sampler)
    device=torch.device("cuda:0")
    calls=[0]
    def count(*args):
        calls[0]+=1
    mod.model.register_forward_pre_hook(count)
    times={j/n:torch.tensor(j/n,dtype=torch.float32,device=device) for n in range(1,5) for j in range(n)}
    def velocity(t,x):
        return mod.model.ode_fn(times[t],x)
    contours={}
    for p in sorted({p for p,_ in rows}):
        with Image.open(rows[p,STYLES[0]][0]) as img:
            contours[p]=structure(img)
    def fused(pair):
        pic,refs=rows[pair]
        c = bank[pic].to(device)
        s, weights = fuse_style_features(torch.cat([bank[p] for p in refs]).to(device),
             MODEL["style_fusion"], MODEL["style_temperature"],content_feature=c,
             content_weight=MODEL["style_content_weight"],norm_preserve=True)
        x = torch.cat((c,s),dim=-1).unsqueeze(1).to(dtype=mod.dtype)
        distance = float(1-torch.nn.functional.cosine_similarity(c,s).item())
        return x,weights.tolist(),distance
    def probe(x):
        v0=velocity(0,x)
        a,b=(x+v0).float().chunk(2,dim=-1)
        gap=float((2*(a-b).norm()/(a.norm()+b.norm()).clamp_min(1e-8)).item())
        return v0,gap
    def signals(key):
        x,_,dist=fused(key)
        return [contours[key[0]][0],dist,probe(x)[1]]
    calibration=calibrate([signals((p,s)) for p in PILOT for s in STYLES])
    config=dict(run_signature=signature,code=script_hashes,calibration=calibration,model=MODEL,
                gpu=gpu,device=torch.cuda.get_device_name(0),pilot=PILOT,weights=model_info["weights_sha256"])
    (ROOT/f"config{gpu}.json").write_text(json.dumps(config,indent=2))
    print("CALIBRATED",calibration,flush=True)
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    for pair in jobs:
        p,s=pair
        pic,_=rows[pair]
        x,weights,dist=fused(pair)
        detail,edges=contours[p]
        calls[0]=0
        t=stamp()
        v0,gap=probe(x)
        route=allocate((detail,dist,gap),calibration)
        chosen=route["steps"]
        y=integrate(x,v0,velocity,chosen)
        ms=1000*(stamp()-t)
        if calls[0]!=chosen:
            raise ValueError(f"Actual NFE {calls[0]} vs selected {chosen}")
        dynamic=y.clone()
        alpha=blend_strength(route["features"]["structure"])
        depth=direction_steps(route["features"]["structure"])
        strength=depth/MODEL["ddim_steps"]
        print("ROUTE",p,s,chosen,round(route["score"],5),flush=True)
        for arm,n,protected in arm_plan(chosen):
            sid=f"{p}_{s}_{arm}"
            if sid in done: continue
            path=out/(sid+".png")
            if arm.startswith("fixed"):
                calls[0]=0
                t=stamp()
                y=integrate(x,velocity(0,x),velocity,n)
                elapsed=1000*(stamp()-t)
                if calls[0]!=n or (n==chosen and not torch.equal(dynamic,y)):
                    raise ValueError("Independent fixed solver differs from selected trajectory")
            else:
                y,elapsed=dynamic,ms
            a,b=y.chunk(2,dim=-1)
            z=pool_endpoints(a,b,mode="slerp")
            cc,ss=x.chunk(2,dim=-1)
            z=apply_ortho_style_residual(z,cc,ss,alpha=MODEL["ortho_style_alpha"])
            guard.edges=edges
            guard.strength=alpha if protected else 0.
            reused=arm.startswith("fixed") and n==chosen
            decode_ms=None
            if reused:
                path.write_bytes((out/f"{p}_{s}_joint.png").read_bytes())
            else:
                torch.manual_seed(MODEL["seed"])
                torch.cuda.manual_seed_all(MODEL["seed"])
                t=stamp()
                mod.get_sample_to_vis(z,path=str(path),device=None,output_size=MODEL["image_size"],
                    ddim_steps=MODEL["ddim_steps"],scale=MODEL["cfg_scale"],prompt=MODEL["prompt"],
                    negative_prompt=MODEL["negative_prompt"],sampler_type="ddim",content_image_path=str(pic),
                    sdedit_strength=strength,use_ddim_inv=True)
                decode_ms=1000*(stamp()-t)
                if guard.count!=depth:
                    raise ValueError("Incorrect trajectory length")
            with Image.open(path) as im:
                if im.size!=(512,512) or im.mode!="RGB":
                    raise ValueError(sid)
                im.load()
            row=dict(sid=sid,photo=p,style=s,arm=arm,steps=n,nfe=n,chosen=chosen,score=route["score"],
                     features=route["features"],gap=gap,distance=dist,structure=detail,weights=weights,
                     protection=guard.strength,ddim_per_direction=depth,sdedit_strength=strength,
                     mean_mask=float(edges.mean()),sha256=sha(path),
                     flow_ms=elapsed,flow_reused=arm=="plain",decode_ms=decode_ms,decode_reused=reused,
                     cached=None if reused else guard.cached,run_signature=signature,gpu=gpu,
                     peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
            write_row(journal,row)
            done[sid]=row
            print("FINISHED",len(done),sid,n,round(decode_ms or 0,1),row["peak_mib"],flush=True)
    print("COMPLETE",gpu,len(done),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("gpu",type=int,choices=(0,1))
    parser.add_argument("--limit",type=int,default=0)
    args=parser.parse_args()
    main(args.gpu,args.limit)

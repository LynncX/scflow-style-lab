"""One SSH session, one SCFlow model, no public listener or persistent user images."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import select
import signal
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from run107 import (MODEL, SRC, STYLES, ROOT, GuardedTrajectory, inputs, launch_model, sha)
from policy import allocate, blend_strength, direction_steps, integrate, structure


PNG="data:image/png;base64,"
CONFIG_HASH="6a55e4732ab6430931d8890e16a96d4c8bef316946a2f9ee4558598d0feab8c6"
# Only the default SCFLOW_DATA path differs from the archived run107.py.
PORTABLE_RUN_HASH="9b329e5909c37807cf7cafe4080e60acc9cb4cba02e2db0a2f265911c702ae7a"
MAX_LINE=20*1024**2
IDLE=900


ALLOWED_KEYS={"image","style","refs","steps","ortho_alpha","protection_scale","mask_gamma"}
REQUIRED_KEYS={"image","style","refs","steps"}


def parse_request(req):
    if (not isinstance(req,dict) or not REQUIRED_KEYS.issubset(req) or not set(req).issubset(ALLOWED_KEYS)
            or type(req["steps"])!=int or not 0<=req["steps"]<=4
            or req["style"] not in (*STYLES,"custom")
            or not isinstance(req["refs"],list) or not 1<=len(req["refs"])<=3):
        raise ValueError("invalid request")
    if "ortho_alpha" in req:
        a=req["ortho_alpha"]
        if isinstance(a,bool) or not isinstance(a,(int,float)) or not np.isfinite(a) or not 0.0<=float(a)<=1.0:
            raise ValueError("invalid ortho_alpha")
    if "protection_scale" in req:
        ps=req["protection_scale"]
        if isinstance(ps,bool) or not isinstance(ps,(int,float)) or not np.isfinite(ps) or not 0.0<=float(ps)<=2.0:
            raise ValueError("invalid protection_scale")
    if "mask_gamma" in req:
        mg=req["mask_gamma"]
        if isinstance(mg,bool) or not isinstance(mg,(int,float)) or not np.isfinite(mg) or not 0.5<=float(mg)<=3.0:
            raise ValueError("invalid mask_gamma")
    images=[req["image"]]
    refs=req["refs"]
    if req["style"]=="custom":
        images.extend(refs)
    elif (any(type(i)!=int or i not in range(3) for i in refs) or len(set(refs))!=len(refs)):
        raise ValueError("invalid reference indices")
    if any(not isinstance(item,str) or not item.startswith(PNG) or len(item)>5*1024**2 for item in images):
        raise ValueError("invalid data URL")
    return req


def normalize_png(data,target):
    """Re-encode only decoded pixels. Never use names, EXIF or arbitrary paths from clients."""
    try:
        raw=base64.b64decode(data.removeprefix(PNG),validate=True)
        with Image.open(io.BytesIO(raw),formats=["PNG"]) as im:
            if not 1<=im.width==im.height<=1024 or getattr(im,"is_animated",False):
                raise ValueError("invalid size")
            Image.fromarray(np.asarray(im.convert("RGB"))).save(target,format="PNG")
    except (Image.DecompressionBombError,OSError,SyntaxError,ValueError) as exc:
        raise ValueError("invalid png") from exc


def dispatch(request,generate,temp_root="/dev/shm"):
    req=parse_request(request)
    with tempfile.TemporaryDirectory(prefix="scflow-live-",dir=temp_root) as tmp:
        content=Path(tmp)/"input.png"
        normalize_png(req["image"],content)
        refs=req["refs"]
        if req["style"]=="custom":
            refs=[]
            for i,data in enumerate(req["refs"]):
                path=Path(tmp)/f"ref{i}.png"
                normalize_png(data,path)
                refs.append(path)
        return generate(req,content,refs)


def route_info(signals,calibration,manual):
    rule=allocate(signals,calibration)
    s=rule["features"]["structure"]
    depth=direction_steps(s)
    return dict(policy="live_fixed" if manual else "live_adaptive",num_steps=manual or rule["steps"],
                calibrated_steps=rule["steps"],difficulty_features=rule["features"],
                difficulty_score=rule["score"],cuts=calibration["cuts"],
                ddim_per_direction=depth,sdedit_strength=depth/MODEL["ddim_steps"],
                protection=blend_strength(s),endpoint_relative_l2=signals[2])


def release_history(guard):
    guard.last=None
    guard.history=[]
    guard.edges=guard.mask=None


def load_config():
    f=ROOT/"frozen"/"config0.json"
    if sha(f)!=CONFIG_HASH:
        raise RuntimeError("calibration changed")
    cfg=json.loads(f.read_text())
    if cfg["model"]!=MODEL:
        raise RuntimeError("model mismatch")
    pkg=SRC/"third_party/scflow_pkg/scflow"
    files=[ROOT/"run107.py",ROOT/"policy.py",SRC/"src/backends/style_fusion.py",
           pkg/"trainer_module.py",pkg/"ldm/models/diffusion/ddim.py"]
    actual={p.name:sha(p) for p in files}
    portable={**cfg["code"],"run107.py":PORTABLE_RUN_HASH}
    if os.environ.get("SCFLOW_SKIP_HASH_CHECK")!="1" and actual not in (cfg["code"],portable):
        raise RuntimeError("source mismatch")
    return cfg


class LiveModel:
    def __init__(self,notify):
        import torch
        from backends.scflow import CLIPEncoder
        self.notify=notify
        torch.set_grad_enabled(False)
        torch.manual_seed(MODEL["seed"])
        self.device=torch.device("cuda:0")
        notify("正在核对模型权重和选步参数")
        self.cfg=load_config()
        for key,file in (("scflow","scflow_last.ckpt"),("unclip","sd21-unclip-l.ckpt")):
            if sha(SRC/"ckpts"/file)!=self.cfg["weights"][key]:
                raise RuntimeError("weight mismatch")
        if sha(Path(os.environ["XDG_CACHE_HOME"])/"clip/ViT-L-14.pt")!=self.cfg["weights"]["clip"]:
            raise RuntimeError("clip mismatch")
        notify("正在加载 SCFlow 和图像解码器")
        rows=inputs()
        refs={s:rows["26",s][1] for s in STYLES}
        self.mod,bank=launch_model({s:(paths[0],paths) for s,paths in refs.items()})
        self.refs={s:[bank[p].to(self.device) for p in paths] for s,paths in refs.items()}
        notify("正在加载上传图片编码器")
        self.encoder=CLIPEncoder(self.device)
        self.guard=GuardedTrajectory(self.mod.sampler)
        self.calls=0
        self.mod.model.register_forward_pre_hook(self.count)

    def count(self,*args):
        self.calls+=1

    def encode(self,path):
        return self.encoder.encode_image(path).detach().float().reshape(1,768)

    def generate(self,req,pic,refs):
        import torch
        from backends.style_fusion import fuse_style_features, pool_endpoints, apply_ortho_style_residual
        start=time.monotonic()
        self.notify("提取照片轮廓与参考画特征")
        with Image.open(pic) as im:
            detail,edges=structure(im)
        c=self.encode(pic)
        styles=([self.encode(path) for path in refs] if req["style"]=="custom"
                else [self.refs[req["style"]][i] for i in refs])
        s,weights=fuse_style_features(torch.cat(styles),MODEL["style_fusion"],MODEL["style_temperature"],
             content_feature=c,content_weight=MODEL["style_content_weight"],norm_preserve=True)
        x=torch.cat((c,s),dim=-1).unsqueeze(1).to(dtype=self.mod.dtype)
        distance=float(1-torch.nn.functional.cosine_similarity(c,s).item())
        def velocity(t,v):
            return self.mod.model.ode_fn(torch.tensor(t,dtype=torch.float32,device=self.device),v)
        self.calls=0
        v0=velocity(0,x)
        a,b=(x+v0).float().chunk(2,dim=-1)
        gap=float((2*(a-b).norm()/(a.norm()+b.norm()).clamp_min(1e-8)).item())
        params=route_info([detail,distance,gap],self.cfg["calibration"],req["steps"])
        n=params["num_steps"]
        self.notify(f"融合 {len(refs)} 幅参考画，执行 {n} 步积分")
        y=integrate(x,v0,velocity,n)
        if self.calls!=n:
            raise RuntimeError("Flow call mismatch")
        z=pool_endpoints(*y.chunk(2,dim=-1),mode="slerp")
        alpha=float(req.get("ortho_alpha",MODEL["ortho_style_alpha"]))
        p_scale=float(req.get("protection_scale",1.0))
        mask_gamma=float(req.get("mask_gamma",1.0))
        z=apply_ortho_style_residual(z,*x.chunk(2,dim=-1),alpha=alpha)
        active_edges=edges if mask_gamma==1.0 else np.power(np.clip(edges,0.0,1.0),mask_gamma,dtype=np.float32)
        self.guard.edges=active_edges
        self.guard.strength=params["protection"]*p_scale
        params["protection"]=self.guard.strength
        params["protection_scale"]=p_scale
        params["ortho_style_alpha"]=alpha
        params["mask_gamma"]=mask_gamma
        output=pic.with_name("output.png")
        torch.manual_seed(MODEL["seed"])
        torch.cuda.manual_seed_all(MODEL["seed"])
        self.notify("正在反演原图、保护轮廓并生成画面")
        try:
            self.mod.get_sample_to_vis(z,path=str(output),device=None,output_size=MODEL["image_size"],
                ddim_steps=MODEL["ddim_steps"],scale=MODEL["cfg_scale"],prompt=MODEL["prompt"],
                negative_prompt=MODEL["negative_prompt"],sampler_type="ddim",content_image_path=str(pic),
                sdedit_strength=params["sdedit_strength"],use_ddim_inv=True)
            if self.guard.count!=params["ddim_per_direction"]:
                raise RuntimeError("DDIM count mismatch")
        finally:
            release_history(self.guard)
        with Image.open(output) as im:
            if im.size!=(512,512) or im.mode!="RGB" or im.format!="PNG":
                raise RuntimeError("unexpected image")
            im.load()
        raw=output.read_bytes()
        params.update(MODEL)
        params.update(ortho_style_alpha=alpha,protection_scale=p_scale,mask_gamma=mask_gamma,
                      model_inference=True,precomputed=False,source="SCFlow-live",nfe=self.calls,
                      style_weights=weights.tolist(),style_id=req["style"],reference_count=len(styles),
                      elapsed_ms=round(1000*(time.monotonic()-start)),reused_initial_velocity=n>1,
                      input_sha256=sha(pic),output_sha256=hashlib.sha256(raw).hexdigest(),
                      calibration_signature=self.cfg["run_signature"],worker_sha256=sha(Path(__file__).resolve()))
        mask=base64.b64encode(np.rint(active_edges*255).astype("uint8").tobytes()).decode("ascii")
        return dict(image=PNG+base64.b64encode(raw).decode("ascii"),params=params,mask=mask)


def serve(send):
    import fcntl
    handle=(ROOT/"worker.lock").open("a")
    try:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        send(dict(error="已有推理会话，请从已启动的工作台打开，或等候空闲释放。"))
        return
    def status(stage):
        send(dict(state="starting",stage=stage))
    status("正在初始化课程 GPU")
    model=LiveModel(status)
    model.notify=lambda stage:send(dict(state="running",stage=stage))
    send(dict(state="ready",stage="模型已就绪"))
    stream=sys.stdin.buffer
    while select.select([stream],[],[],IDLE)[0]:
        line=stream.readline(MAX_LINE+1)
        if not line:
            break
        if len(line)>MAX_LINE:
            send(dict(error="输入图片过大，请缩小后重试。"))
            break
        try:
            result=dispatch(json.loads(line),model.generate)
            send(result)
            del result
        except (ValueError,TypeError):
            send(dict(error="图片格式或参数无效，请重新选择照片与参考画。"))
        except Exception as exc:
            print(type(exc).__name__,file=sys.stderr)
            send(dict(error="模型生成失败，请重试或减小输入图片。"))
        finally:
            del line


if __name__=="__main__":
    # Libraries print progress to stdout, so isolate the wire protocol at fd level.
    wire=os.fdopen(os.dup(1),"w",encoding="utf8",buffering=1)
    os.dup2(2,1)
    def send(data):
        print(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")),file=wire,flush=True)
    def terminate(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGHUP,terminate)
    try:
        serve(send)
    except BrokenPipeError:
        pass
    except Exception as exc:
        print(type(exc).__name__,str(exc)[:180],file=sys.stderr)
        send(dict(error="课程 GPU 初始化失败，请检查服务器环境和剩余显存。"))
        raise SystemExit(1)

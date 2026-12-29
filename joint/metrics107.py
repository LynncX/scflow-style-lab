"""Apply archived per-image evaluator to the verified joint study on 107."""
import csv
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
from verify import load_batch

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get("SCFLOW_DATA", Path.home()))
LAB=Path(os.environ.get("SCFLOW_LAB", Path.home()/"scflow-style-lab"))
EVALUATOR=Path(os.environ.get("SCFLOW_EVALUATOR", LAB/"runs/setup/fixed4_benchmark"))
CONTENT=DATA/"Results/scflow_campus_closeout_v1/generation/inputs"


def evaluate_batch():
    config,_,groups=load_batch(ROOT)
    rows=sorted([r for g in groups.values() for r in g],key=lambda r:r["sid"])
    if hashlib.sha256((EVALUATOR/"evaluate.py").read_bytes()).hexdigest()!=(
            "3a76b577062710df21f63d972ddd46ec9d3f9763cd976c93bc7cfa5735cc78e6"):
        raise ValueError("Archived benchmark changed")
    sys.path.insert(0,str(EVALUATOR))
    import evaluate as ev
    sys.path.insert(0,str(ev.ASSETS/"site_packages"))
    refs=ev.validate_references()
    if len(refs)!=648:
        raise ValueError("Unexpected reference count")
    records=[dict(image_path=str(ROOT/"images"/(r["sid"]+".png")),
                  content_path=str(CONTENT/("campus_"+r["photo"]+".jpg")),
                  style=r["style"],sample_id=r["sid"]) for r in rows]
    print("Verified",len(rows),len(refs),config["run_signature"],flush=True)
    features=[]
    original=ev.frechet
    def capture(x,y):
        if not features:
            features.extend((x,y))
        return original(x,y)
    # Preserve the evaluator's exact feature extraction and class centroids.
    # Its pooled FID would mix repeated inputs and control arms. Do not report it.
    ev.frechet=capture
    try:
        ev.evaluate(records,refs,"cuda:0")
    finally:
        ev.frechet=original
    def unit(a):
        return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))
    x,y=map(unit,features)
    tags=np.array([r["style"] for r in refs])
    classes=sorted(set(tags.tolist()))
    centers=unit(np.stack([y[tags==s].mean(axis=0) for s in classes]))
    scores=x@centers.T
    out=[]
    for i,r in enumerate(rows):
        rec=records[i]
        pred=classes[scores[i].argmax()]
        if rec["sample_id"]!=r["sid"] or pred!=rec["style_retrieved"]:
            raise ValueError(r["sid"])
        entry={k:r[k] for k in ("sid","photo","style","arm","steps","sha256")}
        entry.update(dino=rec["dinov2_vits14_cosine"],lpips=rec["lpips_alex"],
                     hit8=int(pred==r["style"]),pred8=pred,
                     target_cos=float(scores[i,classes.index(r["style"])]))
        out.append(entry)
    tmp=ROOT/"metrics.csv.tmp"
    with tmp.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    tmp.replace(ROOT/"metrics.csv")
    print("METRICS COMPLETE",len(out))


if __name__=="__main__":
    evaluate_batch()

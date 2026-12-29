"""Validate the actual routing decisions before evaluation and offline display."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys


def check_config(a,b):
    for k in ("run_signature","model","code","weights","pilot","calibration"):
        if a[k]!=b[k]:
            raise ValueError(f"Inconsistent workers: {k}")
    c=a["calibration"]
    if (c["count"]!=18 or set(a["pilot"])!={"02","04","26","30","36","38"}
            or len(c["cuts"])!=3 or not 0<c["cuts"][0]<c["cuts"][1]<c["cuts"][2]<1
            or c["weights"]!=dict(structure=.4,distance=.3,gap=.3)):
        raise ValueError("Invalid pilot configuration")


def verify_case(rows,config):
    arms={r["arm"]:r for r in rows}
    if len(rows)!=6 or set(arms)!={"joint","plain","fixed1","fixed2","fixed3","fixed4"}:
        raise ValueError("Missing or duplicate arms")
    main=arms["joint"]
    case=main["photo"]+"_"+main["style"]
    calib=config["calibration"]
    lo,hi=calib["bounds"]
    score=0.
    for i,key in enumerate(("structure","distance","gap")):
        value=main[key]
        if not math.isfinite(value) or hi[i]<=lo[i]:
            raise ValueError("Invalid signal: "+case)
        norm=min(1.,max(0.,(value-lo[i])/(hi[i]-lo[i])))
        if not math.isclose(norm,main["features"][key],abs_tol=1e-10):
            raise ValueError("Normalization mismatch: "+case)
        score+=norm*calib["weights"][key]
    n=1+sum(main["score"]>cut for cut in calib["cuts"])
    weights=main["weights"]
    if (not math.isclose(score,main["score"],abs_tol=1e-10) or n!=main["chosen"]
            or len(weights)!=3 or not all(0<=w<=1 for w in weights)
            or not math.isclose(sum(weights),1,abs_tol=1e-5) or not 0<main["mean_mask"]<=1
            or arms["fixed"+str(n)]["sha256"]!=main["sha256"]):
        raise ValueError("Invalid joint routing or output: "+case)
    for arm,r in arms.items():
        count=int(arm[-1]) if arm.startswith("fixed") else n
        strength=0 if arm=="plain" else .44-.10*main["features"]["structure"]
        depth=8+round(4*main["features"]["structure"])
        if (r["sid"]!=case+"_"+arm or r["run_signature"]!=config["run_signature"]
                or r["ddim_per_direction"]!=depth or r["sdedit_strength"]!=depth/25
                or r["steps"]!=count or r["nfe"]!=count
                or r["decode_reused"]!=(arm==f"fixed{n}") or r["flow_reused"]!=(arm=="plain")
                or not math.isclose(r["protection"],strength,abs_tol=1e-10)
                or any(r[key]!=main[key] for key in ("photo","style","chosen","score","structure",
                                                      "distance","gap","weights","features","mean_mask"))):
            raise ValueError("Inconsistent record: "+r["sid"])
    return {k:main[k] for k in ("steps","score","weights","features","gap","distance","structure",
                                "protection","mean_mask","ddim_per_direction","sdedit_strength")}


def load_batch(root):
    configs=[json.loads((root/f"config{i}.json").read_text(encoding="utf8")) for i in range(2)]
    check_config(*configs)
    config=configs[0]
    signature=hashlib.sha256(json.dumps(config["code"],sort_keys=True).encode()).hexdigest()
    if signature!=config["run_signature"]:
        raise ValueError("Invalid code manifest")
    groups=defaultdict(list)
    for i in range(2):
        lines=(root/f"rows{i}.jsonl").read_text(encoding="utf8").splitlines()
        if len(lines)!=216:
            raise ValueError(f"Incomplete worker {i}")
        for line in lines:
            r=json.loads(line)
            p,s=r["photo"],r["style"]
            if (len(p)!=2 or not p.isdecimal() or s not in ("Art_Nouveau","Cubism","Impressionism")
                    or r["gpu"]!=i):
                raise ValueError(r["sid"])
            groups[f"campus_{p}_{s}"].append(r)
    if len(groups)!=72 or len({k[7:9] for k in groups})!=24:
        raise ValueError("Expected 24 photos × 3 styles")
    cases={k:verify_case(v,config) for k,v in sorted(groups.items())}
    for rows in groups.values():
        for r in rows:
            path=root/"images"/(r["sid"]+".png")
            if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
                raise ValueError(str(path))
    return config,cases,groups


if __name__=="__main__":
    cfg,cases,_=load_batch(Path(sys.argv[1]))
    print(len(cases),"cases verified",sum(c["steps"] for c in cases.values()),"Flow calls")

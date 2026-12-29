"""Transfer verified images once, including all journal entries for exact reconstruction."""
from pathlib import Path
import argparse
import json
import shutil
import zipfile
from verify import load_batch

META=["config0.json","config1.json","rows0.jsonl","rows1.jsonl","masks.json"]
ROOT=Path(__file__).resolve().parent


def pack(pilot):
    cfg,_,groups=load_batch(ROOT)
    out=ROOT/("pilot.zip" if pilot else "full.zip")
    tmp=out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as f:
        for name in META:
            f.write(ROOT/name,name)
        for rows in groups.values():
            for r in rows:
                if r["decode_reused"] or (pilot and r["photo"] not in cfg["pilot"]):
                    continue
                name="images/"+r["sid"]+".png"
                f.write(ROOT/name,name)
    tmp.replace(out)
    print("Archive ready",out,out.stat().st_size)


def unpack(path):
    import re
    with zipfile.ZipFile(path) as f:
        for member in f.namelist():
            if member not in META and not re.fullmatch(
                    r"images/[0-9]{2}_(?:Art_Nouveau|Cubism|Impressionism)_(?:fixed[1-4]|joint|plain)\.png", member):
                raise ValueError(member)
            f.extract(member,path.parent)
    for gpu in range(2):
        for line in (path.parent/f"rows{gpu}.jsonl").read_text().splitlines():
            r=json.loads(line)
            if r["decode_reused"]:
                if (r["sid"]!=r["photo"]+"_"+r["style"]+"_fixed"+str(r["chosen"])
                    or not re.fullmatch(r"[0-9]{2}_(?:Art_Nouveau|Cubism|Impressionism)_fixed[1-4]",r["sid"])):
                    raise ValueError("Malformed record")
                src=path.parent/"images"/(r["photo"]+"_"+r["style"]+"_joint.png")
                if src.exists():
                    shutil.copyfile(src,src.with_name(r["sid"]+".png"))
    if path.name=="full.zip":
        load_batch(path.parent)
        print("All images verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--unpack",type=Path)
    args=parser.parse_args()
    if args.unpack:
        unpack(args.unpack)
    else:
        pack(args.pilot)

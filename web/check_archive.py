"""Check the portable delivery against original experiment bytes, independently of the UI."""
import base64
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile
from build import DEFAULT_OUT, JOINT, UI_FILES, read_json


def check(out,study):
    prefix=out.name+"/"
    shipped=0
    with ZipFile(out.with_suffix(".zip")) as archive:
        entries=archive.namelist()
        expected={prefix+file.relative_to(out).as_posix() for file in out.rglob("*")
                  if file.is_file() and file.suffix in {".html",".js",".css",".svg",".png",".jpg"}}
        expected.update(prefix+name for name in UI_FILES)
        if set(entries)!=expected or len(set(entries))!=len(entries):
            raise ValueError("Archive membership")
        for name in entries:
            data=archive.read(name)  # Read to EOF to check member CRC.
            file=out/name[len(prefix):]
            if data!=file.read_bytes():
                raise ValueError(f"Local file differs from ZIP: {file}")
        web=archive.read(prefix+"data.js").decode("utf8")
        joint=json.loads(web.removeprefix("const DATA = ").rstrip().removesuffix(";"))["joint"]
        budget=read_json(study/"budget.json")["splits"]
        for group in ("all","holdout"):
            block=budget[group]
            table=joint["report"][group]
            for metric in ("f1","ssim","lpips","dino","hit8"):
                for arm,estimate in block["metrics"][metric].items():
                    if arm!="delta" and not math.isclose(table[arm][metric],estimate,abs_tol=1e-12):
                        raise ValueError(f"Incorrect {group} {metric} {arm}")
        for i in range(2):
            for line in (study/f"rows{i}.jsonl").read_text(encoding="utf8").splitlines():
                row=json.loads(line)
                key=f'campus_{row["photo"]}_{row["style"]}'
                suffix="plain" if row["arm"]=="plain" else "j"+str(row["steps"])
                if row["arm"]=="joint" and joint["cases"][key]["steps"]!=row["steps"]:
                    raise ValueError("Wrong automatic budget: "+key)
                asset=key+"_"+suffix
                script=archive.read(prefix+"media/"+asset+".js").decode("ascii").rstrip()
                header=f'loadAsset("{asset}","data:image/png;base64,'
                payload=base64.b64decode(script.removeprefix(header).removesuffix('");'),validate=True)
                if hashlib.sha256(payload).hexdigest()!=row["sha256"]:
                    raise ValueError("Asset digest: "+asset)
                shipped+=1
    if shipped!=432:
        raise ValueError("Missing rows")
    print(len(entries),"members match, CRC OK,",shipped,"row hashes valid, both comparison tables OK")


if __name__=="__main__":
    check(DEFAULT_OUT,JOINT)

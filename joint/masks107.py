"""Recreate the exact model input masks for inspection, independently of the decoder."""
import base64
import json
import numpy as np
from PIL import Image
from run107 import inputs, ROOT, STYLES, sha
from policy import structure


def main():
    jobs=inputs()
    masks={}
    for photo in sorted(set(p for p,_ in jobs)):
        with Image.open(jobs[photo,STYLES[0]][0]) as im:
            detail,m=structure(im)
        encoded=base64.b64encode(np.rint(m*255).astype("uint8").tobytes()).decode("ascii")
        masks[photo]=dict(structure=detail,mean_mask=float(m.mean()),pixels=encoded)
    pack=dict(policy=sha(ROOT/"policy.py"),masks=masks)
    (ROOT/"masks.json").write_text(json.dumps(pack))
    print("MASKS",len(masks))


if __name__=="__main__":
    main()

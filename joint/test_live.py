import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import live_worker
from live_worker import parse_request, normalize_png, release_history, route_info, dispatch


def url(size=(18,18), fmt='PNG'):
    f=io.BytesIO()
    Image.new("RGB",size,"navy").save(f,format=fmt)
    return "data:image/png;base64,"+base64.b64encode(f.getvalue()).decode("ascii")


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.req=dict(image=url(),style="Cubism",refs=[0,1,2],steps=0)

    def test_frozen_calibration_and_portable_sources(self):
        # Use the actual release files. The external GPU checkout is absent in CPU tests.
        root=Path(__file__).resolve().parent
        frozen=root/"frozen"/"config0.json"
        cfg=json.loads(frozen.read_bytes())
        local_hash=live_worker.sha
        def digest(path):
            if path.name in {"ddim.py","trainer_module.py","style_fusion.py"}:
                return cfg["code"][path.name]
            return local_hash(path)
        with patch.object(live_worker,"sha",side_effect=digest):
            self.assertEqual(live_worker.load_config(),cfg)
        for name in ("run107.py","policy.py","ddim.py","trainer_module.py","style_fusion.py","config0.json"):
            def changed(path):
                return "0"*64 if path.name==name else digest(path)
            with self.subTest(changed=name),patch.object(live_worker,"sha",side_effect=changed):
                with self.assertRaisesRegex(RuntimeError,"source mismatch|calibration changed"):
                    live_worker.load_config()

    def test_only_valid_requests(self):
        self.assertEqual(parse_request(self.req),self.req)
        for name,value in (("steps",True),("steps",5),("steps",-1),("style","../input"),
                           ("refs",[1,1]),("refs",[]),("refs",[3]),("refs",[False]),
                           ("image","data:text/plain,hi"),("refs",[url()])):
            with self.subTest(field=name),self.assertRaises(ValueError):
                parse_request(dict(self.req,**{name:value}))
        custom=dict(self.req,style="custom",refs=[url(),url()])
        self.assertEqual(parse_request(custom),custom)
        tuned=dict(self.req,ortho_alpha=0.65,protection_scale=1.2,mask_gamma=1.5)
        self.assertEqual(parse_request(tuned),tuned)
        for bad_k,bad_v in (("ortho_alpha",-0.1),("ortho_alpha",1.1),("ortho_alpha",True),
                            ("protection_scale",-0.2),("protection_scale",2.5),("protection_scale",False),
                            ("mask_gamma",0.4),("mask_gamma",3.1),("mask_gamma",True)):
            with self.subTest(field=bad_k,val=bad_v),self.assertRaises(ValueError):
                parse_request(dict(self.req,**{bad_k:bad_v}))
        with self.assertRaises(ValueError):
            parse_request(dict(self.req,path="extra"))

    def test_skip_hash_check_env_opt_in(self):
        root=Path(__file__).resolve().parent
        cfg=json.loads((root/"frozen"/"config0.json").read_bytes())
        def fake_sha(path):
            return live_worker.CONFIG_HASH if path.name=="config0.json" else "1"*64
        with patch.object(live_worker,"sha",side_effect=fake_sha), \
                patch.dict("os.environ",{"SCFLOW_SKIP_HASH_CHECK":"1"}):
            self.assertEqual(live_worker.load_config(),cfg)

    def test_verify_actual_png(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'input.png'
            for data in (url((33,20)),url((1025,1025)),url(fmt='JPEG'),url()[:35],"data:image/png;base64,***"):
                with self.assertRaises(ValueError):
                    normalize_png(data,target)
            normalize_png(url(),target)
            with Image.open(target) as src:
                self.assertEqual(src.size,(18,18))

    def test_automatic_fixed_metadata(self):
        cal={"bounds":[[0]*3,[1]*3],"cuts":[.25,.5,.75]}
        for manual in (0,1,2,3,4):
            data=route_info([.7,.7,.7],cal,manual)
            self.assertEqual(data["num_steps"],manual or 3)
            self.assertEqual(data["calibrated_steps"],3)
            self.assertEqual(data["policy"],"live_fixed" if manual else "live_adaptive")
            self.assertEqual(data["ddim_per_direction"],11)
            self.assertAlmostEqual(data["protection"],.37)

    def test_temporary_images_removed_on_error_and_success(self):
        class Guard:
            history=['sensitive']
            last=mask=edges='sensitive'
        seen=[]
        def fake(req,path,refs):
            seen.append(path)
            self.assertTrue(path.exists())
            self.assertEqual(refs,[0,1,2])
            return {"image":url()}
        def bad(req,path,refs):
            seen.append(path)
            self.assertTrue(refs[0].exists())
            raise RuntimeError()
        with tempfile.TemporaryDirectory() as d:
            dispatch(self.req,fake,d)
            with self.assertRaises(RuntimeError):
                dispatch(dict(self.req,style='custom',refs=[url()]),bad,d)
            self.assertEqual(list(Path(d).iterdir()),[])
        self.assertFalse(any(p.exists() for p in seen))
        g=Guard()
        release_history(g)
        self.assertIsNone(g.last)
        self.assertFalse(g.history)
        self.assertIsNone(g.mask)
        self.assertIsNone(g.edges)

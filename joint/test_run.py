import tempfile
import unittest
from pathlib import Path
from run107 import arm_plan, write_row, restore, job_order, shard


class StorageTests(unittest.TestCase):
    def test_parent_sets_sampling_device(self):
        from run107 import place_decoder
        class FakeModule:
            device="cpu"
            def to(self,device):
                self.device=device
                for part in ("model","unclip_model","ema_model"):
                    if getattr(self,part,None) is not None:
                        getattr(self,part).to(device)
                return self
        module=FakeModule()
        module.ema_model=FakeModule()
        module.model, module.unclip_model=FakeModule(),FakeModule()
        place_decoder(module, "cuda:0")
        self.assertEqual(module.device,"cuda:0")
        self.assertEqual(module.unclip_model.device,module.device)
        self.assertEqual(module.model.device,module.device)
        self.assertEqual(module.ema_model.device,"cpu")

    def test_roles(self):
        for i in range(1,5):
            jobs=arm_plan(i)
            self.assertEqual(len(jobs),6)
            self.assertEqual(jobs[0],("joint",i,True))
            self.assertEqual(jobs[1],("plain",i,False))
            self.assertEqual([j[1] for j in jobs[2:]], [1,2,3,4])
        records={(p,s):None for p in ("02","26","30","05","01") for s in ("Cubism","Art_Nouveau","Impressionism")}
        items=job_order(records)
        self.assertEqual(items[0],("26","Art_Nouveau"))
        self.assertEqual(set(items),set(records))
        self.assertFalse(set(shard(items,0))&set(shard(items,1)))
        self.assertEqual(set(items),set(shard(items,0))|set(shard(items,1)))

    def test_no_resume_if_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"rows0.jsonl"
            from run107 import sha
            (root/"images").mkdir()
            image=root/"images/test.png"
            image.write_bytes(b"test")
            write_row(path, dict(sid="test",sha256=sha(image),run_signature="A"))
            self.assertEqual(list(restore(path,"A")),["test"])
            with self.assertRaises(ValueError):
                restore(path,"B")
            image.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                restore(path,"A")

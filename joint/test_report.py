import unittest
from offline_table import comparison


class ReportTest(unittest.TestCase):
    def fixture(self):
        records=[]
        for p in ("02","03","04"):
            for arm in ["joint","fixed1","fixed2","fixed3","fixed4","plain","old_adaptive"]:
                steps=int(arm[-1]) if arm.startswith("fixed") else int(p)
                records.append(dict(photo=p,style="Cubism",arm=arm,steps=steps,sha256=str(steps),
                    f1=.2*steps,ssim=.2,dino=.23,lpips=.17,hit8=0))
        return records

    def test_aggregates(self):
        data=comparison(self.fixture())
        self.assertEqual(data["joint"]["steps"],3)
        self.assertAlmostEqual(data["random"]["f1"],.6)
        self.assertEqual(data["plain"]["hit8"],0)

    def test_missing_pair_or_stale_metrics(self):
        cases=self.fixture()
        with self.assertRaises(ValueError):
            comparison(cases[1:])
        cases[1]["ssim"]=float("nan")
        with self.assertRaises(ValueError):
            comparison(cases)

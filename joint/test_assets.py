import unittest
from copy import deepcopy
from verify import verify_case, check_config


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(run_signature="a",pilot=["02","04","26","30","36","38"],
                           code={},model={},weights={},
                           calibration=dict(bounds=[[.1]*3,[.9]*3],cuts=[.25,.5,.75],count=18,
                            weights=dict(structure=.4,distance=.3,gap=.3)))
        base=dict(photo="26",style="Cubism",chosen=2,structure=.5,distance=.5,gap=.5,
                  features=dict(structure=.5,distance=.5,gap=.5),score=.5,
                  weights=[.2,.4,.4],mean_mask=.22,run_signature="a",ddim_per_direction=10,sdedit_strength=.4)
        self.rows=[dict(base,sid="26_Cubism_"+arm,steps=n,nfe=n,arm=arm,
                        protection=0 if arm=="plain" else .39,decode_reused=arm=="fixed2",
                        flow_reused=arm=="plain",sha256="joint" if arm=="fixed2" else arm)
                   for arm,n in zip(("joint","plain","fixed1","fixed2","fixed3","fixed4"),[2,2,1,2,3,4])]

    def test_edge_and_exports(self):
        self.assertEqual(verify_case(self.rows,self.config)["steps"],2)
        check_config(self.config,deepcopy(self.config))

    def test_require_matching_input_and_arms(self):
        for key,value in (("nfe",4),("run_signature","b"),("score",.4),
                          ("distance",.6),("weights",[.2,.8,.4]),("chosen",3),
                          ("protection",.1),("sha256","changed"),("ddim_per_direction",12)):
            rows=deepcopy(self.rows)
            rows[0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify_case(rows,self.config)
        for broken in (self.rows[:5],self.rows+[self.rows[0]]):
            with self.assertRaises(ValueError):
                verify_case(broken,self.config)

    def test_calibration_matches(self):
        other=deepcopy(self.config)
        other["calibration"]["cuts"][0]+=1e-4
        with self.assertRaises(ValueError):
            check_config(self.config,other)

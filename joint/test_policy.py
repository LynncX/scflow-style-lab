import unittest
import numpy as np
from PIL import Image
from policy import calibrate, allocate, integrate, structure, blend_strength, apply_anchor, mask_at


class JointPolicyTests(unittest.TestCase):
    def setUp(self):
        self.features = np.array([[x, x/4, x/9] for x in range(1, 19)], dtype=float)
        self.cal = calibrate(self.features)

    def test_budget_is_per_input(self):
        decisions = [allocate(row, self.cal) for row in self.features]
        self.assertEqual({d["steps"] for d in decisions}, {1, 2, 3, 4})
        for d in decisions:
            score = d["score"]
            self.assertEqual(d["steps"], 1 + sum(score > t for t in self.cal["cuts"]))
            f = d["features"]
            self.assertAlmostEqual(score, .40*f['structure']+.30*f['distance']+.30*f['gap'])
        self.assertEqual(allocate([-1,-1,-1], self.cal)["steps"], 1)
        self.assertEqual(allocate([100,100,100], self.cal)["steps"], 4)
        with self.assertRaises(ValueError):
            allocate([0, 1, float("nan")], self.cal)
        with self.assertRaises(ValueError):
            calibrate(np.zeros((18,3)))

    def test_integrator_reuses_first_evaluation_and_reaches_end(self):
        for n in range(1,5):
            times=[]
            def v(t,x):
                times.append(t)
                return x+t
            x=1.
            y=integrate(x,v(0,x),v,n)
            self.assertEqual(times, [i/n for i in range(n)])
            self.assertAlmostEqual(y,2*(1+1/n)**n-2)
        with self.assertRaises(ValueError):
            integrate(1.,2.,None,5)

    def test_protection_follows_structure_not_flat_background(self):
        a = np.full((768,768), 30, np.uint8)
        score0, flat = structure(Image.fromarray(a))
        a[170:540,225:240]=220
        a[440:465,70:510]=220
        score, mask = structure(Image.fromarray(a))
        self.assertGreater(score, score0)
        self.assertEqual(mask.shape, (96,96))
        self.assertLess(flat.max(), .01)
        self.assertGreater(mask[52:60].max(), .50)
        self.assertLess(mask[:8].max(), .01)
        self.assertTrue(0<blend_strength(.5)<1)
        self.assertTrue((mask_at(mask, 10, 12, .4) >= mask_at(mask, 0, 12, .4)).all())

    def test_aligned_ddim_anchoring(self):
        # At DDIM index 2, p_sample returns the latent after index 1.
        history=[0.,1.,2.,3.]
        self.assertAlmostEqual(apply_anchor(10.,history,2,.25), 8.)
        self.assertAlmostEqual(apply_anchor(10.,history,0,.25), 7.5)
        self.assertAlmostEqual(apply_anchor(10.,history,0,0.),10.)
        with self.assertRaises(IndexError):
            apply_anchor(10.,history,-1,.25)

    def test_sparse_scenes_use_less_noise(self):
        from policy import direction_steps
        self.assertEqual([direction_steps(x/4) for x in range(5)], [8,9,10,11,12])
        self.assertGreater(blend_strength(0),blend_strength(1))
        self.assertLess(blend_strength(0),.5)
        with self.assertRaises(ValueError):
            direction_steps(1.1)


if __name__ == "__main__":
    unittest.main()

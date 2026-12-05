"""Regression checks for the AOI union and fractional-response contracts."""
import unittest
import numpy as np
import pandas as pd
from ip8.analysis.aoi_phase4 import cumulative_visible
from ip8.analysis.aoi_phase6 import fit, overlap
from ip8.analysis.aoi_phase6_measurement import union_clock


class Phase6Contracts(unittest.TestCase):
    def test_union_intersects_but_does_not_double_count(self):
        a=(np.array([0,10,30]),np.array([True,False]),np.array([0,10,10]))
        b=(np.array([0,5,20,30]),np.array([False,True,False]),np.array([0,0,15,15]))
        clock=union_clock([a,b])
        np.testing.assert_array_equal(cumulative_visible(clock,np.array([0,5,10,15,20,30])),
                                      [0,5,10,15,20,20])

    def test_recall_overlap_excludes_one_sided_scores(self):
        data=pd.DataFrame({"age":[0]*5+[1]*5,"turn_recall":[3,3,3,4,4,3,3,3,5,5]})
        mask,levels=overlap(data,"RQ2_recall")
        self.assertEqual(levels,"3")
        self.assertEqual(mask.sum(),6)

    def test_fractional_logit_handles_observed_zero_and_one(self):
        rng=np.random.default_rng(17)
        n=80
        age=np.repeat([0,1],n//2)
        data=pd.DataFrame({"age":age,"mrt_z":rng.normal(size=n),"vsm_z":rng.normal(size=n),
            "recall_center":rng.integers(-2,3,n),"local_coverage":rng.uniform(.5,1,n),
            "phase":np.where(rng.random(n)<.5,"Part1","Part2"),
            "observed_block_position":rng.integers(1,4,n),
            "dwell_fraction":np.clip(.21+.15*age+rng.normal(0,.065,n),0,1)})
        data.loc[0,"dwell_fraction"]=0
        data.loc[n-1,"dwell_fraction"]=1
        cfg={"minimum_per_age":8,"minimum_nonboundary_variation":5}
        result,status,_=fit(data,"RQ1",cfg)
        self.assertEqual(status,"estimated")
        self.assertEqual((result["zero_n"],result["one_n"]),(1,1))
        self.assertGreater(result["contrasts"]["age"]["effect_pp"],10)
        data["dwell_fraction"]=0
        self.assertEqual(fit(data,"RQ1",cfg)[1],"insufficient_outcome_variation")

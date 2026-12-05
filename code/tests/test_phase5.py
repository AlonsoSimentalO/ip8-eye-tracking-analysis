"""Nontrivial repeated-observation design and estimator contracts."""
import unittest
import numpy as np
from ip8.models.statistical.association import gls_equations, fit_association, design, contrast
from ip8.analysis.phase5 import prepare


class Phase5Contracts(unittest.TestCase):
    def test_block_GLS_matches_dense_correlated_solution(self):
        x=np.array([[1,0],[1,2],[1,3],[1,1],[1,4]],float);y=np.array([1,3,3,0,5.],float)
        groups=np.array(['a','a','b','b','b']);sigma=.3;tau=.7
        v=sigma*np.eye(5)+tau*(groups[:,None]==groups[None,:])
        a,b=gls_equations(x,y,groups,sigma,tau)
        np.testing.assert_allclose(a,x.T@np.linalg.solve(v,x),atol=1e-12)
        np.testing.assert_allclose(b,x.T@np.linalg.solve(v,y),atol=1e-12)

    def test_quality_decomposition_preserves_episode_support(self):
        rows=[{'person_alias':'a','overall_support_percent':80,'MRT40':10,'VSM24':5},
              {'person_alias':'a','overall_support_percent':100,'MRT40':10,'VSM24':5},
              {'person_alias':'b','overall_support_percent':60,'MRT40':20,'VSM24':15}]
        scaling={'MRT40':{'mean':15,'sample_sd':5},'VSM24':{'mean':10,'sample_sd':5}}
        data=prepare(rows,scaling,{'quality_reference_percent':90,'quality_unit_percentage_points':10})
        self.assertEqual([r['Support_within_10pp'] for r in data],[-1.,1.,0.])
        for r in data:
            self.assertAlmostEqual(90+10*(r['Support_between_10pp']+r['Support_within_10pp']),r['overall_support_percent'])
        self.assertEqual(data[2]['MRT_z'],1)

    def test_mixed_estimator_reordering_and_units(self):
        rng=np.random.default_rng(1953);groups=np.repeat(np.arange(35),6)
        z=rng.normal(size=35);x=np.column_stack([np.ones(len(groups)),np.tile([-1,0,1,-1,0,1],35),np.repeat(z,6)])
        y=x@np.array([.3,.025,-.02])+np.repeat(rng.normal(0,.04,35),6)+rng.normal(0,.015,len(groups))
        cfg={'optimizers':['lbfgs','bfgs','powell'],'maximum_iterations':1000,'boundary_icc':1e-6}
        fit,_=fit_association(x,y,groups,cfg)
        self.assertIn('MixedLM',fit['method'])
        np.testing.assert_allclose(fit['beta'],[.3,.025,-.02],atol=.025)
        order=rng.permutation(len(groups));other,_=fit_association(x[order],y[order],groups[order],cfg)
        np.testing.assert_allclose(fit['beta'],other['beta'],atol=1e-8)
        c=contrast(fit,np.array([0,1,0]),'slope')
        self.assertLess(c['lower_95'],.025);self.assertGreater(c['upper_95'],.025)

    def test_rank_deficiency_is_reported_not_silently_dropped(self):
        fit,log=fit_association(np.ones((12,2)),np.arange(12)/20,np.repeat(range(4),3),{})
        self.assertIsNone(fit);self.assertEqual(log[0]['status'],'rank_deficient')


if __name__=='__main__':unittest.main()

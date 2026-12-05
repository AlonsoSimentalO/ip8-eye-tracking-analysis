"""Scientific geometry, unknown-state and transfer-direction contracts."""
import unittest
import numpy as np
from ip8.features.aoi import contains,visible,polygon_at,memberships,states,state_transitions
from ip8.analysis.aoi_transfer import compare,translation


class AOIMeasurementContracts(unittest.TestCase):
    def test_membership_boundary_and_nonfinite_are_explicit(self):
        square=np.array([[0,0],[10,0],[10,10],[0,10]],float)
        points=np.array([[5,5],[0,5],[11,5],[np.nan,5]])
        self.assertEqual(contains(np.tile(square,(4,1,1)),points).tolist(),[True,True,False,False])

    def test_visibility_detects_crossing_without_inside_vertices(self):
        crossing=np.array([[[-1,4],[11,4],[11,6],[-1,6]]],float)
        outside=np.array([[[20,20],[30,20],[30,30],[20,30]]],float)
        self.assertTrue(visible(crossing,(0,0,10,10))[0])
        self.assertFalse(visible(outside,(0,0,10,10))[0])

    def test_interpolation_does_not_interpolate_activation(self):
        square=np.array([[0,0],[10,0],[10,10],[0,10]],float)
        obj={'keyframes':[{'time_us':0,'active':False,'vertices':square.tolist()},
            {'time_us':10000,'active':True,'vertices':(square+[10,0]).tolist()}]}
        poly,active=polygon_at(obj,np.array([5000,10000,20000]))
        self.assertEqual(active.tolist(),[False,True,True]);self.assertEqual(poly[0,0].tolist(),[5.,0.])
        hit,seen,on=memberships([obj],np.array([20000]),np.array([[15,5]]),(0,0,30,30),20000)
        self.assertFalse(on[0,0])

    def test_unknown_overlap_and_brief_runs_never_bridge(self):
        t=np.arange(300)*1000;w=np.full(300,1000.)
        for middle in [-1,-2,3]:
            state=np.r_[np.ones(140),np.full(20,middle),np.full(140,2)].astype(int)
            events,_=state_transitions(t,state,w,60)
            self.assertEqual(len(events),0)
        events,_=state_transitions(t,np.r_[np.ones(150),np.full(150,2)],w,100)
        self.assertEqual(len(events),1)
        gapped=t.copy();gapped[150:]+=10000
        events,_=state_transitions(gapped,np.r_[np.ones(150),np.full(150,2)],w,100)
        self.assertEqual(len(events),0)

    def test_states_preserve_overlap_instead_of_first_column(self):
        labels=states(np.array([[1,1],[1,0],[0,0],[0,1]],bool),np.array([True,True,True,False]))
        self.assertEqual(labels.tolist(),[-2,1,0,-1])

    def test_transfer_translation_direction_and_empty_mask_failure(self):
        a=np.zeros((32,32),bool);a[8:17,9:14]=True
        b=np.roll(np.roll(a,3,axis=1),-2,axis=0)
        self.assertEqual(translation(a,b),(3,-2))
        self.assertEqual(compare(np.zeros_like(a),np.zeros_like(a)),(None,None))

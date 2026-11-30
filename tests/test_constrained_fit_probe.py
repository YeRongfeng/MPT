from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from bspline_utils import create_bspline_geometry_matrices
from simulation.curvature_constrained_fit_probe import optimize_controls


class ConstrainedFitProbeTest(unittest.TestCase):
    def test_objective_and_constraint_jacobians_match_finite_differences(self):
        fit = create_bspline_geometry_matrices(50,26,3)
        audit = create_bspline_geometry_matrices(201,26,3)
        knots = fit[3]
        greville = np.array([np.mean(knots[i+1:i+4]) for i in range(26)])
        controls = np.c_[greville,.03*np.sin(2*np.pi*greville)]
        target = fit[0]@controls+np.array([.001,-.002])
        checked=[]
        def inspect(fun,x0,jac,method,constraints,options):
            for column in (0,1,20,43):
                plus,minus=x0.copy(),x0.copy();plus[column]+=1e-7;minus[column]-=1e-7
                actual=(fun(plus)-fun(minus))/2e-7
                self.assertAlmostEqual(actual,jac(x0)[column],places=7)
                actual=(constraints['fun'](plus)-constraints['fun'](minus))/2e-7
                np.testing.assert_allclose(actual,constraints['jac'](x0)[:,column],atol=1e-5,rtol=1e-5)
            checked.append(True)
            return SimpleNamespace(x=x0)
        with patch('geometry.constrained_fit.minimize',side_effect=inspect):
            optimize_controls(controls,target,fit[0],audit,10.,1.6)
        self.assertEqual(checked,[True])

    def test_stability_constraint_jacobian_in_rotated_frame(self):
        fit = create_bspline_geometry_matrices(50,26,3)
        audit = create_bspline_geometry_matrices(201,26,3)
        knots=fit[3]
        g=np.array([np.mean(knots[i+1:i+4]) for i in range(26)])
        controls=np.c_[g,.03*np.sin(2*np.pi*g)]
        xy=-10.+(np.arange(100)+.5)*.2
        yaw=-np.pi+np.arange(36)*2*np.pi/36
        field=.5+.05*xy[None,:,None]+.07*xy[:,None,None]+.03*np.sin(yaw)[None,None,:]
        rotation=np.array([[np.cos(.6),-np.sin(.6)],[np.sin(.6),np.cos(.6)]])
        world=(torch.tensor(field,dtype=torch.float32),rotation,np.array([-2.,-1.]))
        checked=[]
        def inspect(fun,x0,jac,method,constraints,options):
            size=len(audit[0])
            for column in (0,1,20,43):
                plus,minus=x0.copy(),x0.copy();plus[column]+=1e-4;minus[column]-=1e-4
                actual=(constraints['fun'](plus)[-size:]-constraints['fun'](minus)[-size:])/2e-4
                np.testing.assert_allclose(actual,constraints['jac'](x0)[-size:,column],atol=.003,rtol=.02)
            checked.append(True)
            return SimpleNamespace(x=x0)
        with patch('geometry.constrained_fit.minimize',side_effect=inspect):
            optimize_controls(controls,fit[0]@controls,fit[0],audit,5.,1.6,world=world)
        self.assertEqual(checked,[True])


if __name__=='__main__':unittest.main()

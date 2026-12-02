"""Current forest training must use the generator's h/a/b and the new fit limit."""
import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from boundary_constrained_path import DEMONSTRATION_FIT_SEMANTIC_VERSION
from dataLoader_dit import compute_map_yaw_bins, STABILITY_MAP_SEMANTIC_VERSION
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
from posterior_pipeline import save_checkpoint


class ForestTrainingParametersTest(unittest.TestCase):
    def test_current_geometry_and_curvature(self):
        self.assertEqual(SAFETY_COST_CONFIG.stability_h_meters,0.22624381082183254)
        self.assertEqual(SAFETY_COST_CONFIG.stability_a_meters,0.249)
        self.assertEqual(SAFETY_COST_CONFIG.stability_b_meters,0.29153)
        self.assertEqual(SAFETY_COST_CONFIG.curvature_limit,1.6)
        self.assertEqual(MAP_CONFIG.dataset_root,Path(__file__).resolve().parents[1]/'data/forest')
        self.assertIn('kappa1p6',DEMONSTRATION_FIT_SEMANTIC_VERSION)
        self.assertNotEqual(STABILITY_MAP_SEMANTIC_VERSION,
                            'yaw_esdf_hwy_upward_nz_no_transpose_cell_center_xy_uniform_v3')

    def test_stability_matches_actual_generator(self):
        source = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py')
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_map_yaw_bins')
        namespace = {'torch':torch,'np':np}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
        slope = np.deg2rad(np.array([0.,15.,35.,45.,49.,52.,55.,60.,75.]))
        azimuth = np.linspace(-np.pi,np.pi,17)
        nx = np.sin(slope)[:,None]*np.cos(azimuth)[None,:]
        ny = np.sin(slope)[:,None]*np.sin(azimuth)[None,:]
        nz = np.broadcast_to(np.cos(slope)[:,None],nx.shape).copy()
        for sign in (1.,-1.):
            actual = compute_map_yaw_bins(nx,ny,sign*nz,yaw_bins=36)
            expected = namespace['compute_map_yaw_bins'](nx,ny,sign*nz,yaw_bins=36)
            self.assertTrue(torch.equal(actual,expected))

    def test_checkpoints_record_active_physical_parameters(self):
        with tempfile.TemporaryDirectory(prefix='mpt-forest-params-') as directory:
            path = Path(directory)/'checkpoint.pth'
            save_checkpoint(path,torch.nn.Linear(1,1),{})
            saved = torch.load(path,map_location='cpu',weights_only=False)
            self.assertEqual(saved['safety_cost_config'],SAFETY_COST_CONFIG.to_dict())


if __name__=='__main__':
    unittest.main()

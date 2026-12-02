import pickle
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from map_config import SAFETY_COST_CONFIG
from posterior_pipeline import (
    stage2_environment_selection, _require_stage2_prior_physical_config,
    _require_stage2_initial_target_semantics, _require_demo_target_semantics,
    DEMO_TARGET_SEMANTICS, CONSTRAINED_TARGET_SEMANTICS,
)
from geometry.constrained_training import target_contract
from grad_optimizer import privileged_cost_contract


class ForestStage2SetupTest(unittest.TestCase):
    def test_stage2_accepts_supported_stage1_target_formats(self):
        _require_stage2_initial_target_semantics({'demo_target_semantics': DEMO_TARGET_SEMANTICS})
        constrained = {'demo_target_semantics': CONSTRAINED_TARGET_SEMANTICS,
                       'training_data_contract': target_contract()}
        _require_stage2_initial_target_semantics(constrained)
        # This exception applies only to Stage-2 initialization, not Stage-1 resume.
        with self.assertRaises(ValueError):
            _require_demo_target_semantics(constrained)

    def test_earlier_constrained_targets_are_valid_for_initialization_only(self):
        from geometry.constrained_training import SAMPLED_TARGET_SEMANTICS, CURVATURE_TRIGGERED_TARGET_SEMANTICS
        from posterior_pipeline import _require_constrained_target_contract
        for version in (SAMPLED_TARGET_SEMANTICS, CURVATURE_TRIGGERED_TARGET_SEMANTICS):
            with self.subTest(version=version):
                old = {'demo_target_semantics': version,
                       'training_data_contract': dict(target_contract(), semantic_version=version)}
                _require_stage2_initial_target_semantics(old)
                _require_constrained_target_contract(old, initializing=True)
                with self.assertRaises(ValueError):
                    _require_constrained_target_contract(old, initializing=False)
                old['training_data_contract']['curvature_limit'] = 2.1
                with self.assertRaisesRegex(ValueError, 'contract'):
                    _require_stage2_initial_target_semantics(old)

    def test_stage2_rejects_unknown_or_changed_target_contract(self):
        with self.assertRaises(ValueError):
            _require_stage2_initial_target_semantics({'demo_target_semantics': 'obsolete'})
        with self.assertRaisesRegex(ValueError, 'contract'):
            _require_stage2_initial_target_semantics(
                {'demo_target_semantics': CONSTRAINED_TARGET_SEMANTICS,
                 'training_data_contract': {}})
        with self.assertRaises(ValueError):
            _require_stage2_initial_target_semantics(
                {'demo_target_semantics': CONSTRAINED_TARGET_SEMANTICS,
                 'training_data_contract': target_contract()}, expected='scout_protocol')

    def select(self, directory, same_source, crop_centers=None):
        root = Path(directory)
        for split in ('train','val'):
            env = root/split/'env000000'
            env.mkdir(parents=True)
            data = {'dataset_phase':split,'crop':{'mother_map_sample':{
                'source_file':'/fixture/shared.laz' if same_source else '/fixture/'+split+'.laz'}}}
            if crop_centers is not None:
                data['crop']['mother_map_sample'].update(
                    source_center_xy=crop_centers[split], patch_size_m=20., crop_yaw_deg=37.)
            with (env/'map.p').open('wb') as stream:
                pickle.dump(data,stream)
            (env/'path_0.p').touch()
        args = SimpleNamespace(dataFolder=str(root),stage2_validation_data=str(root),
            stage2_validation_split='val',stage2_train_environments=1,
            stage2_validation_environments=1,stage2_split_seed=20260821)
        stage1 = {'train':['env000000'],'validation':['env000000'],
                  'semantic_version':'legacy_same_environment_train_val_v1','seed':None}
        return stage2_environment_selection(args,{'stage1_environment_split':stage1})

    def test_identical_env_numbers_on_independent_tiles_are_accepted(self):
        with tempfile.TemporaryDirectory(prefix='mpt-forest-split-') as directory:
            result = self.select(directory,False)
        self.assertEqual(result['train'],['env000000'])
        self.assertEqual(result['validation'],['env000000'])
        self.assertNotEqual(result['independent_source_tiles']['train'],result['independent_source_tiles']['val'])

    def test_same_source_tile_is_still_rejected(self):
        with tempfile.TemporaryDirectory(prefix='mpt-forest-split-') as directory:
            with self.assertRaisesRegex(ValueError,'share raw source tiles'):
                self.select(directory,True)

    def test_shared_tile_disjoint_crops_are_labeled_without_changing_split(self):
        with tempfile.TemporaryDirectory(prefix='mpt-forest-split-') as directory:
            result = self.select(directory, True, {'train': [0., 0.], 'val': [35., 0.]})
        self.assertEqual(result['train'], ['env000000'])
        self.assertEqual(result['validation'], ['env000000'])
        self.assertNotIn('independent_source_tiles', result)
        self.assertTrue(result['physical_crop_disjoint'])
        self.assertIn('not_strict_ood', result['evidence_label'])
        self.assertAlmostEqual(result['minimum_shared_source_crop_clearance_lower_bound_m'],
                               35.-20.*2**.5)

    def test_shared_tile_overlapping_crops_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix='mpt-forest-split-') as directory:
            with self.assertRaisesRegex(ValueError, 'crop separation'):
                self.select(directory, True, {'train': [0., 0.], 'val': [10., 0.]})

    def test_stage1_physical_configuration_is_checked_before_stage2(self):
        args = SimpleNamespace(vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters)
        checkpoint = {'vehicle_radius_meters':args.vehicle_radius_meters,
                      'safety_cost_config':SAFETY_COST_CONFIG.to_dict()}
        _require_stage2_prior_physical_config(checkpoint,args)
        for key in ('stability_h_meters','stability_a_meters','stability_b_meters','curvature_limit'):
            with self.subTest(key=key):
                wrong = {**checkpoint,'safety_cost_config':{**checkpoint['safety_cost_config'],key:99.}}
                with self.assertRaisesRegex(ValueError,key):
                    _require_stage2_prior_physical_config(wrong,args)

    def test_cost_contract_records_new_geometry(self):
        self.assertEqual(privileged_cost_contract()['stability']['geometry_meters'],
                         {'h':SAFETY_COST_CONFIG.stability_h_meters,
                          'a':SAFETY_COST_CONFIG.stability_a_meters,
                          'b':SAFETY_COST_CONFIG.stability_b_meters})


if __name__=='__main__':
    unittest.main()

import unittest
import xml.etree.ElementTree as ET

import numpy as np

from simulation.export_scout_contract import (
    collision_volumes,
    resolve_contact,
    source_friction_references,
)


class ScoutContractTest(unittest.TestCase):
    def test_fixed_joint_and_collision_rotation_are_in_base_frame(self):
        robot = ET.fromstring('''<robot>
          <link name="base_link"/>
          <link name="sensor"><collision><geometry><box size="0.2 0.4 0.6"/></geometry></collision></link>
          <joint name="sensor_mount" type="fixed">
            <parent link="base_link"/><child link="sensor"/>
            <origin xyz="1 0 0.4" rpy="0 0 1.5707963267948966"/>
          </joint>
        </robot>''')
        record, = collision_volumes(robot)
        np.testing.assert_allclose(record["aabb_base_min_m"], [.8, -.1, .1], atol=1e-12)
        np.testing.assert_allclose(record["aabb_base_max_m"], [1.2, .1, .7], atol=1e-12)

    def test_rotated_wheel_cylinder_axis_not_its_visual_mesh(self):
        robot = ET.fromstring('''<robot><link name="base_link"><collision>
          <origin rpy="1.5707963267948966 0 0"/>
          <geometry><cylinder radius="0.2" length="0.1"/></geometry>
        </collision></link></robot>''')
        record, = collision_volumes(robot)
        np.testing.assert_allclose(record["aabb_base_max_m"], [.2, .05, .2], atol=1e-9)
        np.testing.assert_allclose(record["aabb_base_min_m"], [-.2, -.05, -.2], atol=1e-9)

    def test_sensor_zero_radius_placeholder_is_identified(self):
        robot = ET.fromstring('''<robot><link name="base_link"><collision>
          <geometry><sphere radius="0"/></geometry>
        </collision></link></robot>''')
        record, = collision_volumes(robot)
        self.assertTrue(record["zero_volume_placeholder"])

    def test_description_defaults_are_not_source_tag_intentions(self):
        collision = ET.fromstring('''<collision><surface><friction><ode><mu>3</mu></ode></friction></surface></collision>''')
        defaults = {"mu": 1., "mu2": 1., "kp": 1e12, "kd": 1., "min_depth": 0., "max_contacts": 10}
        resolved = resolve_contact(collision, defaults)
        self.assertEqual(resolved["mu"], {"value": 3., "source": "emitted_sdf_explicit"})
        self.assertEqual(resolved["mu2"], {"value": 1., "source": "installed_sdf_schema_default"})
        self.assertEqual(resolved["max_contacts"]["value"], 10)

    def test_wheel_joint_reference_not_mistaken_for_link_reference(self):
        robot = ET.fromstring('''<robot><link name="wheel_link"/><joint name="wheel"/>
          <gazebo reference="wheel"><mu1>10</mu1><mu2>10</mu2></gazebo>
        </robot>''')
        record, = source_friction_references(robot)
        self.assertEqual(record["reference_target_type"], "joint")
        self.assertEqual(record["mu1_written"], 10)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import math
from pathlib import Path
import unittest

from simulation.reset_settling import settled_window

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sim_batch', ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py')
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


def samples(begin=1., end=2., step=.05, **changes):
    result=[]
    for i in range(round((end-begin)/step)+1):
        s=dict(stamp_s=begin+i*step,x=0.,y=0.,z=1.,roll=0.,pitch=0.,yaw=0.,
               linear_x=0.,linear_y=0.,linear_z=0.,angular_x=0.,angular_y=0.,angular_z=0.)
        s.update(changes);result.append(s)
    return result


class SimulationEfficiencyTest(unittest.TestCase):
    def test_shards_cover_every_task_once_without_reordering_each_worker(self):
        tasks=[dict(task_id=i*3+1) for i in range(17)]
        parts=[batch.task_shard(tasks,i,2) for i in range(2)]
        self.assertEqual(sorted(t['task_id'] for p in parts for t in p),[t['task_id'] for t in tasks])
        self.assertFalse({t['task_id'] for t in parts[0]} & {t['task_id'] for t in parts[1]})
        self.assertEqual(batch.task_shard(tasks,0,1),tasks)

    def test_invalid_shard_is_rejected(self):
        for i,n in [(0,0),(-1,2),(2,2)]:
            with self.assertRaises(ValueError):batch.task_shard([],i,n)

    def test_stable_window_requires_minimum_time_fresh_odometry_and_full_window(self):
        self.assertIsNotNone(settled_window(samples(),0.,2.))
        self.assertIsNone(settled_window(samples(0.,1.),0.,1.))
        self.assertIsNone(settled_window(samples(),0.,3.))
        self.assertIsNone(settled_window(samples(1.5,2.),0.,2.))

    def test_falling_or_rotating_is_not_settled(self):
        self.assertIsNone(settled_window(samples(linear_z=.2),0.,2.))
        self.assertIsNone(settled_window(samples(angular_y=.2),0.,2.))
        s=samples()
        for i,row in enumerate(s):row['z']-=i*.01
        self.assertIsNone(settled_window(s,0.,2.))

    def test_yaw_wrap_does_not_look_like_a_full_rotation(self):
        s=samples(yaw=math.pi-.001)
        s[-1]['yaw']=-math.pi+.001
        measured=settled_window(s,0.,2.)
        self.assertIsNotNone(measured)
        self.assertLess(measured['orientation_excursion_rad'],.01)

    def test_pre_reset_and_nonfinite_samples_do_not_satisfy_settling(self):
        self.assertIsNone(settled_window(samples(0.,1.),1.,3.))
        s=samples();s[-1]['linear_x']=float('nan')
        self.assertIsNone(settled_window(s,0.,2.))


if __name__=='__main__':
    unittest.main()
